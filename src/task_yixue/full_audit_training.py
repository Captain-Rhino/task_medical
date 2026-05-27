from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from task_yixue.audit import json_safe
from task_yixue.pseudo_pipeline import create_overlay_preview, remap_labels, write_nnunet_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="把 TotalSegmentator 全量审计结果转成训练集，并执行 MONAI/nnU-Net 训练验证。")
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("outputs/totalseg_full_label_audit_fast"),
        help="全量审计输出目录，要求包含 summary.json。",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("outputs/full_audit_training"),
        help="新训练集与训练结果输出目录。",
    )
    parser.add_argument("--task", default="total_mr", help="TotalSegmentator 任务名。")
    parser.add_argument("--validation-study-id", default=None, help="可选，显式指定按 study 级划分的验证集病例。")
    parser.add_argument("--skip-existing", action="store_true", help="已有中间结果时跳过。")
    parser.add_argument("--dataset-id", type=int, default=702, help="nnU-Net 数据集 ID。")
    parser.add_argument("--unet-epochs", type=int, default=1, help="3D U-Net 演示训练轮数。")
    parser.add_argument("--unet-batch-size", type=int, default=1, help="3D U-Net batch size。")
    parser.add_argument("--unet-num-samples", type=int, default=1, help="3D U-Net 每个样本随机裁剪块数。")
    parser.add_argument("--unet-roi-size", type=int, nargs=3, default=(64, 64, 64), help="3D U-Net patch 大小。")
    parser.add_argument("--unet-spacing", type=float, nargs=3, default=(1.5, 1.5, 1.5), help="3D U-Net spacing。")
    parser.add_argument("--unet-channels", type=int, nargs="+", default=(8, 16, 32, 64), help="3D U-Net 通道配置。")
    parser.add_argument(
        "--nnunet-trainer-class-name",
        default="nnUNetTrainer_1epoch",
        help="nnU-Net trainer class，默认使用 1 epoch 演示版。",
    )
    parser.add_argument("--nnunet-config", default="3d_fullres", help="nnU-Net 配置名。")
    parser.add_argument(
        "--nnunet-device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="nnU-Net 训练/推理设备。",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def load_audit_summary(audit_dir: Path) -> dict[str, Any]:
    summary_path = audit_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"找不到全量审计汇总: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def pick_validation_study(series_results: list[dict[str, Any]], all_labels: list[str], requested: str | None) -> str:
    labeled = [item for item in series_results if item["labels_present"]]
    by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in labeled:
        by_study[item["study_id"]].append(item)

    # 验证集按 study 划分，避免同一病例不同序列同时落入训练和验证，造成结果泄漏。
    if requested:
        if requested not in by_study:
            raise ValueError(f"指定的 validation study 不存在或没有非空标签序列: {requested}")
        train_labels = {
            label
            for study_id, items in by_study.items()
            if study_id != requested
            for item in items
            for label in item["labels_present"]
        }
        missing = [label for label in all_labels if label not in train_labels]
        if missing:
            raise ValueError(f"指定验证集 {requested} 会导致训练集缺少标签: {missing}")
        return requested

    candidates: list[tuple[int, str]] = []
    for study_id, items in by_study.items():
        train_labels = {
            label
            for other_study, other_items in by_study.items()
            if other_study != study_id
            for item in other_items
            for label in item["labels_present"]
        }
        if all(label in train_labels for label in all_labels):
            candidates.append((len(items), study_id))

    if candidates:
        # 优先选样本数最少、但不导致训练集缺标签的 study，尽量把更多样本留给训练。
        candidates.sort()
        return candidates[0][1]

    fallback = sorted((len(items), study_id) for study_id, items in by_study.items())
    return fallback[0][1]


def copy_if_needed(src: Path, dst: Path, skip_existing: bool) -> None:
    ensure_dir(dst.parent)
    if skip_existing and dst.exists():
        return
    shutil.copy2(src, dst)


def build_cases(
    args: argparse.Namespace,
    summary: dict[str, Any],
    selected_labels: list[str],
    validation_study_id: str,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    labeled_series = [item for item in summary["series_results"] if item["labels_present"]]

    # 训练阶段只保留已经出现过非空标签的序列，空标签序列不进入当前多器官监督训练集。
    for index, item in enumerate(labeled_series, start=1):
        case_id = f"case_{index:03d}"
        case_root = ensure_dir(args.work_dir / "cases" / case_id)
        image_path = Path(item["image_nifti"])
        raw_label_path = Path(item["label_nifti"])
        remapped_label_path = case_root / "label_train.nii.gz"
        overlay_path = case_root / "overlay.png"

        if not image_path.exists():
            raise FileNotFoundError(f"审计图像不存在: {image_path}")
        if not raw_label_path.exists():
            raise FileNotFoundError(f"审计标签不存在: {raw_label_path}")

        if not (args.skip_existing and remapped_label_path.exists()):
            label_stats = remap_labels(raw_label_path, remapped_label_path, args.task, selected_labels)
        else:
            label_stats = {}
            # 复用全量审计里原始标签统计，避免在 skip 场景下重新扫一遍体数据。
            for label_name in selected_labels:
                label_stats[label_name] = int(item["label_stats"].get(label_name, 0))

        if not (args.skip_existing and overlay_path.exists()):
            create_overlay_preview(image_path, remapped_label_path, overlay_path)

        split = "validation" if item["study_id"] == validation_study_id else "training"
        cases.append(
            {
                "case_id": case_id,
                "series_key": item["series_key"],
                "study_id": item["study_id"],
                "series_uid": item["series_uid"],
                "series_description": item["series_description"],
                "body_part_examined": item["body_part_examined"],
                "image_nifti": str(image_path),
                "raw_label_nifti": str(raw_label_path),
                "label_nifti": str(remapped_label_path),
                "overlay_png": str(overlay_path),
                "label_stats": label_stats,
                "split": split,
            }
        )
    return cases


def build_dataset_payload(selected_labels: list[str], description: str, training: list[dict[str, str]], validation: list[dict[str, str]], testing: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "description": description,
        "modality": {"0": "MR"},
        "labels": {"background": 0, **{label_name: index for index, label_name in enumerate(selected_labels, start=1)}},
        "training": training,
        "validation": validation,
        "testing": testing,
    }


def export_datasets(
    args: argparse.Namespace,
    cases: list[dict[str, Any]],
    selected_labels: list[str],
) -> dict[str, Path]:
    dataset_root = ensure_dir(args.work_dir / "dataset")
    images_tr = ensure_dir(dataset_root / "imagesTr")
    labels_tr = ensure_dir(dataset_root / "labelsTr")
    images_ts = ensure_dir(dataset_root / "imagesTs")
    labels_ts = ensure_dir(dataset_root / "labelsTs")

    monai_training: list[dict[str, str]] = []
    monai_validation: list[dict[str, str]] = []
    monai_testing: list[dict[str, str]] = []
    nnunet_training: list[dict[str, str]] = []
    nnunet_testing: list[dict[str, str]] = []
    split_train: list[str] = []
    split_val: list[str] = []

    # MONAI 和 nnU-Net 共用同一份重映射标签，但目录组织不同，这里一次性导出两套索引文件。
    for case in cases:
        basename = f"{case['case_id']}.nii.gz"
        tr_image = images_tr / basename
        tr_label = labels_tr / basename
        copy_if_needed(Path(case["image_nifti"]), tr_image, args.skip_existing)
        copy_if_needed(Path(case["label_nifti"]), tr_label, args.skip_existing)

        train_entry = {
            "image": str(tr_image.relative_to(dataset_root)),
            "label": str(tr_label.relative_to(dataset_root)),
        }
        nnunet_training.append(train_entry)

        case_stem = case["case_id"]
        if case["split"] == "training":
            monai_training.append(train_entry)
            split_train.append(case_stem)
        else:
            ts_image = images_ts / basename
            ts_label = labels_ts / basename
            copy_if_needed(Path(case["image_nifti"]), ts_image, args.skip_existing)
            copy_if_needed(Path(case["label_nifti"]), ts_label, args.skip_existing)
            test_entry = {
                "image": str(ts_image.relative_to(dataset_root)),
                "label": str(ts_label.relative_to(dataset_root)),
            }
            monai_validation.append(test_entry)
            monai_testing.append(test_entry)
            nnunet_testing.append(test_entry)
            split_val.append(case_stem)

    monai_payload = build_dataset_payload(
        selected_labels=selected_labels,
        description="基于 TotalSegmentator 全量审计结果整理的 MONAI 训练集",
        training=monai_training,
        validation=monai_validation,
        testing=monai_testing,
    )
    nnunet_payload = build_dataset_payload(
        selected_labels=selected_labels,
        description="基于 TotalSegmentator 全量审计结果整理的 nnU-Net 训练集",
        training=nnunet_training,
        validation=[],
        testing=nnunet_testing,
    )

    monai_json = dataset_root / "dataset_monai.json"
    nnunet_json = dataset_root / "dataset_nnunet.json"
    split_json = dataset_root / "split_fold0.json"
    monai_json.write_text(json.dumps(monai_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    nnunet_json.write_text(json.dumps(nnunet_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    split_json.write_text(json.dumps({"fold_0": {"train": split_train, "val": split_val}}, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "dataset_root": dataset_root,
        "monai_json": monai_json,
        "nnunet_json": nnunet_json,
        "split_json": split_json,
    }


def run_subprocess(command: list[str], extra_env: dict[str, str] | None = None) -> None:
    env = None
    if extra_env:
        env = os.environ.copy()
        env.update(extra_env)
    subprocess.run(command, check=True, env=env)


def train_unet(args: argparse.Namespace, dataset_root: Path, dataset_json_path: Path, out_channels: int) -> Path:
    output_dir = args.work_dir / "unet3d_run"
    command = [
        sys.executable,
        "-m",
        "task_yixue.train_unet3d",
        "--dataset-root",
        str(dataset_root),
        "--dataset-json",
        str(dataset_json_path),
        "--output-dir",
        str(output_dir),
        "--max-epochs",
        str(args.unet_epochs),
        "--batch-size",
        str(args.unet_batch_size),
        "--num-samples",
        str(args.unet_num_samples),
        "--out-channels",
        str(out_channels),
        "--roi-size",
        *(str(v) for v in args.unet_roi_size),
        "--spacing",
        *(str(v) for v in args.unet_spacing),
        "--channels",
        *(str(v) for v in args.unet_channels),
        "--strides",
        *(str(2) for _ in range(len(args.unet_channels) - 1)),
    ]
    run_subprocess(command)
    return output_dir


def train_nnunet(args: argparse.Namespace, nnunet_config_path: Path) -> dict[str, Path]:
    nnunet_work_dir = args.work_dir / "nnunet_run"
    # 演示训练默认关闭 compile，避免小规模任务里把时间花在编译初始化上。
    nnunet_env = {"nnUNet_compile": "f"}
    prepare_cmd = [
        sys.executable,
        "-m",
        "task_yixue.run_nnunet",
        "--input-config",
        str(nnunet_config_path),
        "--mode",
        "prepare",
        "--work-dir",
        str(nnunet_work_dir),
        "--trainer-class-name",
        args.nnunet_trainer_class_name,
        "--configs",
        args.nnunet_config,
        "--device",
        args.nnunet_device,
        "--n-proc",
        "1",
    ]
    train_cmd = [
        sys.executable,
        "-m",
        "task_yixue.run_nnunet",
        "--input-config",
        str(nnunet_config_path),
        "--mode",
        "train",
        "--work-dir",
        str(nnunet_work_dir),
        "--trainer-class-name",
        args.nnunet_trainer_class_name,
        "--configs",
        args.nnunet_config,
        "--device",
        args.nnunet_device,
        "--fold",
        "0",
    ]
    run_subprocess(prepare_cmd, extra_env=nnunet_env)
    run_subprocess(train_cmd, extra_env=nnunet_env)
    return {"work_dir": nnunet_work_dir}


def find_nnunet_validation_summary(nnunet_root: Path) -> Path | None:
    matches = sorted(nnunet_root.rglob("fold_0/validation/summary.json"))
    return matches[0] if matches else None


def find_latest_nnunet_log(nnunet_root: Path) -> Path | None:
    matches = sorted(nnunet_root.rglob("fold_0/training_log_*.txt"))
    return matches[-1] if matches else None


def parse_nnunet_log_metrics(log_path: Path | None) -> dict[str, float | str] | None:
    if log_path is None or not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8")
    # 演示 trainer 不一定会生成官方 validation summary，这里从日志里兜出最关键的训练指标。
    patterns = {
        "train_loss": r"train_loss ([0-9.]+)",
        "val_loss": r"val_loss ([0-9.]+)",
        "epoch_time_s": r"Epoch time: ([0-9.]+) s",
        "best_ema_pseudo_dice": r"New best EMA pseudo Dice: ([0-9.]+)",
    }
    result: dict[str, float | str] = {"log_path": str(log_path)}
    for key, pattern in patterns.items():
        matches = re.findall(pattern, text)
        if matches:
            result[key] = float(matches[-1])
    return result


def read_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_report(
    path: Path,
    args: argparse.Namespace,
    selected_labels: list[str],
    validation_study_id: str,
    cases: list[dict[str, Any]],
    dataset_paths: dict[str, Path],
    nnunet_config_path: Path,
    unet_output_dir: Path,
    nnunet_outputs: dict[str, Path],
) -> None:
    train_count = sum(1 for case in cases if case["split"] == "training")
    val_count = sum(1 for case in cases if case["split"] == "validation")
    by_study = Counter(case["study_id"] for case in cases)
    unet_summary = read_json_if_exists(unet_output_dir / "summary.json")
    nnunet_summary_path = find_nnunet_validation_summary(args.work_dir / "nnunet" / "nnUNet_results")
    nnunet_summary = read_json_if_exists(nnunet_summary_path)
    nnunet_log_metrics = parse_nnunet_log_metrics(find_latest_nnunet_log(args.work_dir / "nnunet" / "nnUNet_results"))

    lines = [
        "# 全量审计结果训练报告",
        "",
        "## 数据集概况",
        "",
        f"- 审计来源: `{args.audit_dir}`",
        f"- 总样本数: `{len(cases)}`",
        f"- 训练样本数: `{train_count}`",
        f"- 验证样本数: `{val_count}`",
        f"- 验证集 study: `{validation_study_id}`",
        f"- 标签数: `{len(selected_labels)}`",
        f"- 标签列表: `{selected_labels}`",
        "",
        "## Study 分布",
        "",
    ]
    for study_id, count in sorted(by_study.items()):
        lines.append(f"- `{study_id}`: `{count}`")

    lines.extend(
        [
            "",
            "## 产物",
            "",
            f"- MONAI datalist: `{dataset_paths['monai_json']}`",
            f"- nnU-Net datalist: `{dataset_paths['nnunet_json']}`",
            f"- nnU-Net split: `{dataset_paths['split_json']}`",
            f"- nnU-Net config: `{nnunet_config_path}`",
            f"- 3D U-Net 输出: `{unet_output_dir}`",
            f"- nnU-Net 工作目录: `{nnunet_outputs['work_dir']}`",
        ]
    )

    if unet_summary is not None:
        lines.extend(
            [
                "",
                "## 3D U-Net",
                "",
                f"- best_metric: `{unet_summary['best_metric']}`",
                f"- best_metric_epoch: `{unet_summary['best_metric_epoch']}`",
            ]
        )

    if nnunet_summary is not None:
        lines.extend(
            [
                "",
                "## nnU-Net",
                "",
                f"- validation summary: `{nnunet_summary_path}`",
                f"- foreground mean Dice: `{nnunet_summary.get('foreground_mean', {}).get('Dice', 'N/A')}`",
            ]
        )
    elif nnunet_log_metrics is not None:
        lines.extend(
            [
                "",
                "## nnU-Net",
                "",
                f"- training log: `{nnunet_log_metrics['log_path']}`",
                f"- train_loss: `{nnunet_log_metrics.get('train_loss', 'N/A')}`",
                f"- val_loss: `{nnunet_log_metrics.get('val_loss', 'N/A')}`",
                f"- epoch_time_s: `{nnunet_log_metrics.get('epoch_time_s', 'N/A')}`",
                f"- best_ema_pseudo_dice: `{nnunet_log_metrics.get('best_ema_pseudo_dice', 'N/A')}`",
            ]
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    summary = load_audit_summary(args.audit_dir)
    # 训练标签集合直接以全量审计里“实际出现过的标签”为准，避免人为裁剪类别。
    selected_labels = list(summary["aggregate"]["existing_labels"])
    if not selected_labels:
        raise ValueError("全量审计结果中没有任何非空标签，无法构建训练集。")

    validation_study_id = pick_validation_study(summary["series_results"], selected_labels, args.validation_study_id)
    args.work_dir = ensure_dir(args.work_dir)

    cases = build_cases(args, summary, selected_labels, validation_study_id)
    write_json(args.work_dir / "cases.json", {"cases": cases})

    dataset_paths = export_datasets(args, cases, selected_labels)
    write_json(
        args.work_dir / "dataset_manifest.json",
        {
            "validation_study_id": validation_study_id,
            "selected_labels": selected_labels,
            "dataset_root": str(dataset_paths["dataset_root"]),
            "monai_json": str(dataset_paths["monai_json"]),
            "nnunet_json": str(dataset_paths["nnunet_json"]),
            "split_json": str(dataset_paths["split_json"]),
        },
    )

    nnunet_config_path = write_nnunet_config(
        config_path=args.work_dir / "configs" / "nnunet_input.yaml",
        dataset_root=dataset_paths["dataset_root"],
        dataset_json_path=dataset_paths["nnunet_json"],
        work_dir=args.work_dir,
        dataset_id=args.dataset_id,
        split_json_path=dataset_paths["split_json"],
    )

    unet_output_dir = train_unet(args, dataset_paths["dataset_root"], dataset_paths["monai_json"], len(selected_labels) + 1)
    nnunet_outputs = train_nnunet(args, nnunet_config_path)

    write_report(
        path=args.work_dir / "training_report.md",
        args=args,
        selected_labels=selected_labels,
        validation_study_id=validation_study_id,
        cases=cases,
        dataset_paths=dataset_paths,
        nnunet_config_path=nnunet_config_path,
        unet_output_dir=unet_output_dir,
        nnunet_outputs=nnunet_outputs,
    )

    print(f"训练样本数: {sum(1 for case in cases if case['split'] == 'training')}")
    print(f"验证样本数: {sum(1 for case in cases if case['split'] == 'validation')}")
    print(f"验证集 study: {validation_study_id}")
    print(f"MONAI datalist: {dataset_paths['monai_json']}")
    print(f"nnU-Net datalist: {dataset_paths['nnunet_json']}")
    print(f"训练报告: {args.work_dir / 'training_report.md'}")


if __name__ == "__main__":
    main()
