from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import yaml
from PIL import Image
from totalsegmentator.map_to_binary import class_map

from task_yixue.audit import collect_series, finalize_series, json_safe, sanitize


DEFAULT_DEMO_LABELS = ["liver", "spleen", "kidney_right", "kidney_left", "urinary_bladder"]
PREFERRED_KEYWORDS = ("t1", "t2", "lava", "fse", "fs", "inphase", "outphase", "water", "quick3d")
EXCLUDED_KEYWORDS = ("dwi", "adc", "eadc", "scout", "loc", "muse")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DICOM 拆分 + TotalSegmentator 伪标注 + MONAI 数据集整理流水线。")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="原始 DICOM 数据目录。")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("outputs/pseudo_pipeline_demo"),
        help="流水线输出根目录。",
    )
    parser.add_argument("--task", default="total_mr", help="TotalSegmentator 任务名。")
    parser.add_argument(
        "--roi-subset",
        nargs="*",
        default=DEFAULT_DEMO_LABELS,
        help="TotalSegmentator 仅输出的目标器官集合，默认使用演示用核心器官。",
    )
    parser.add_argument(
        "--selected-labels",
        nargs="*",
        default=DEFAULT_DEMO_LABELS,
        help="训练用标签集合，会被重映射为连续类别 ID。",
    )
    parser.add_argument("--max-studies", type=int, default=4, help="最多处理多少个病例目录。")
    parser.add_argument("--max-series-per-study", type=int, default=1, help="每个病例最多选多少个序列。")
    parser.add_argument(
        "--preferred-body-parts",
        nargs="*",
        default=[],
        help="优先处理的解剖区域，如 ABDOMEN PELVIS。",
    )
    parser.add_argument(
        "--totalseg-device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="TotalSegmentator 推理设备。",
    )
    parser.add_argument("--totalseg-fast", action="store_true", help="启用 TotalSegmentator fast 模式。")
    parser.add_argument("--skip-existing", action="store_true", help="已有中间结果时直接跳过。")
    parser.add_argument("--train-unet", action="store_true", help="整理完数据后启动 MONAI 3D U-Net 演示训练。")
    parser.add_argument("--train-nnunet", action="store_true", help="整理完数据后启动 nnU-Net 演示训练与推理。")
    parser.add_argument("--unet-epochs", type=int, default=1, help="3D U-Net 演示训练轮数。")
    parser.add_argument("--unet-batch-size", type=int, default=1, help="3D U-Net batch size。")
    parser.add_argument("--unet-num-samples", type=int, default=1, help="每个样本裁剪块数。")
    parser.add_argument("--unet-roi-size", type=int, nargs=3, default=(64, 64, 64), help="3D U-Net patch 大小。")
    parser.add_argument("--unet-spacing", type=float, nargs=3, default=(1.5, 1.5, 1.5), help="3D U-Net spacing。")
    parser.add_argument(
        "--unet-channels",
        type=int,
        nargs="+",
        default=(8, 16, 32, 64),
        help="3D U-Net 通道配置。",
    )
    parser.add_argument(
        "--nnunet-trainer-class-name",
        default="nnUNetTrainer_1epoch",
        help="nnU-Net trainer class，默认 1epoch 演示版。",
    )
    parser.add_argument("--nnunet-config", default="3d_fullres", help="nnU-Net 配置名。")
    parser.add_argument(
        "--nnunet-device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="nnU-Net 训练和推理设备。",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def score_series(series: dict[str, Any], preferred_body_parts: tuple[str, ...]) -> int:
    if not series["volume_candidate"]:
        return -10_000
    desc = str(series["series_description"]).lower()
    # 分数只用于演示流水线里的序列筛选，优先保留更像腹盆部解剖 MR 的体数据。
    score = int(series["file_count"])
    if any(keyword in desc for keyword in EXCLUDED_KEYWORDS):
        score -= 2_000
    if any(keyword in desc for keyword in PREFERRED_KEYWORDS):
        score += 500
    if "3d" in desc:
        score += 100
    if "water" in desc:
        score += 180
    if "inphase" in desc:
        score += 150
    if "t2" in desc:
        score += 140
    if "t1" in desc:
        score += 120
    if "fat" in desc:
        score -= 180
    if "outphase" in desc:
        score -= 40
    if preferred_body_parts and series["body_part_examined"] in preferred_body_parts:
        score += 250
    rows, cols = series["shape_2d"]
    score += int((rows * cols) / 10_000)
    return score


def select_series(data_dir: Path, max_studies: int, max_series_per_study: int, preferred_body_parts: tuple[str, ...]) -> list[dict[str, Any]]:
    studies, summary = collect_series(data_dir)
    study_rows, _ = finalize_series(studies)
    selected: list[dict[str, Any]] = []
    for study in study_rows[:max_studies]:
        candidate_series = study["series"]
        if preferred_body_parts:
            preferred_candidates = [series for series in study["series"] if series["body_part_examined"] in preferred_body_parts]
            if not preferred_candidates:
                continue
            candidate_series = preferred_candidates
        # 同一病例内部先排序再限额，避免把多个近似序列都放进演示集，导致样本重复度过高。
        ranked = sorted(
            candidate_series,
            key=lambda series: (score_series(series, preferred_body_parts), series["file_count"]),
            reverse=True,
        )
        picked = 0
        for series in ranked:
            if not series["volume_candidate"]:
                continue
            if score_series(series, preferred_body_parts) < 0:
                continue
            selected.append(series)
            picked += 1
            if picked >= max_series_per_study:
                break
    if not selected:
        raise RuntimeError(f"在 {data_dir} 中没有找到适合伪标注的 3D 序列。审计摘要: {summary}")
    return selected


def copy_dicom_series(dicom_paths: list[str], output_dir: Path, skip_existing: bool) -> list[Path]:
    ensure_dir(output_dir)
    outputs: list[Path] = []
    for path_str in dicom_paths:
        src = Path(path_str)
        dst = output_dir / src.name
        outputs.append(dst)
        if skip_existing and dst.exists():
            continue
        shutil.copy2(src, dst)
    return outputs


def convert_dicom_series_to_nifti(dicom_files: list[Path], output_path: Path, skip_existing: bool) -> None:
    if skip_existing and output_path.exists():
        return
    ensure_dir(output_path.parent)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(path) for path in dicom_files])
    image = reader.Execute()
    sitk.WriteImage(image, str(output_path))


def prepare_totalseg_env(
    runtime_dir: Path,
    home_dir: Path | None = None,
    weights_dir: Path | None = None,
) -> dict[str, str]:
    # TotalSegmentator 会在 HOME 和 matplotlib 配置目录写缓存；这里统一重定向到工作目录，避免污染用户环境。
    home_dir = ensure_dir(home_dir or (runtime_dir / "totalseg_home"))
    weights_dir = ensure_dir(weights_dir or (runtime_dir / "totalseg_weights"))
    config_path = home_dir / "config.json"
    if not config_path.exists():
        config_path.write_text(
            json.dumps(
                {"totalseg_id": "local_demo", "send_usage_stats": False, "prediction_counter": 0},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    env = os.environ.copy()
    env["TOTALSEG_HOME_DIR"] = str(home_dir)
    env["TOTALSEG_WEIGHTS_PATH"] = str(weights_dir)
    env["MPLCONFIGDIR"] = str(ensure_dir(runtime_dir / "mplconfig"))
    return env


def resolve_runtime_device(device_name: str) -> str:
    if device_name == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                return "gpu"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"
    return "gpu" if device_name == "cuda" else device_name


def run_totalsegmentator(
    image_path: Path,
    output_path: Path,
    task: str,
    roi_subset: list[str],
    device_name: str,
    fast: bool,
    runtime_dir: Path,
    skip_existing: bool,
    home_dir: Path | None = None,
    weights_dir: Path | None = None,
) -> None:
    if skip_existing and output_path.exists():
        return
    ensure_dir(output_path.parent)
    command = [
        str(Path(sys.executable).with_name("TotalSegmentator")),
        "-i",
        str(image_path),
        "-o",
        str(output_path),
        "--task",
        task,
        "--ml",
        "-d",
        resolve_runtime_device(device_name),
    ]
    if roi_subset:
        command.extend(["-rs", *roi_subset])
    if fast:
        command.append("--fast")
    subprocess.run(command, check=True, env=prepare_totalseg_env(runtime_dir, home_dir=home_dir, weights_dir=weights_dir))


def remap_labels(raw_label_path: Path, output_path: Path, task: str, selected_labels: list[str]) -> dict[str, int]:
    label_map = class_map[task]
    name_to_id = {name: label_id for label_id, name in label_map.items()}
    missing = [name for name in selected_labels if name not in name_to_id]
    if missing:
        raise ValueError(f"以下标签不在 {task} 的类别表中: {missing}")

    nii = nib.load(str(raw_label_path))
    raw = np.asarray(nii.get_fdata(), dtype=np.int16)
    remapped = np.zeros_like(raw, dtype=np.uint8)
    stats: dict[str, int] = {}
    # 训练集标签必须重映射成从 1 开始的连续类别 ID，避免把 TotalSegmentator 的稀疏原始类别号直接带进训练。
    for new_id, label_name in enumerate(selected_labels, start=1):
        voxels = raw == name_to_id[label_name]
        remapped[voxels] = new_id
        stats[label_name] = int(np.count_nonzero(voxels))

    nib.save(nib.Nifti1Image(remapped, nii.affine, nii.header), str(output_path))
    return stats


def create_overlay_preview(image_path: Path, label_path: Path, output_path: Path) -> None:
    image = np.asarray(nib.load(str(image_path)).get_fdata(), dtype=np.float32)
    label = np.asarray(nib.load(str(label_path)).get_fdata(), dtype=np.int16)

    if image.ndim != 3 or label.ndim != 3:
        return

    # 优先挑有标签的中间切片，预览图才更能说明伪标注质量。
    nonzero_slices = np.where(np.any(label > 0, axis=(0, 1)))[0]
    slice_idx = int(nonzero_slices[len(nonzero_slices) // 2]) if len(nonzero_slices) else image.shape[2] // 2
    image_slice = image[:, :, slice_idx]
    label_slice = label[:, :, slice_idx]
    lo, hi = np.percentile(image_slice, [1, 99])
    if float(hi) <= float(lo):
        hi = float(lo) + 1.0
    image_u8 = (np.clip((image_slice - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([image_u8, image_u8, image_u8], axis=-1)
    palette = np.array(
        [
            [0, 0, 0],
            [255, 99, 71],
            [60, 179, 113],
            [65, 105, 225],
            [255, 215, 0],
            [186, 85, 211],
            [255, 140, 0],
            [70, 130, 180],
        ],
        dtype=np.uint8,
    )
    for label_id in np.unique(label_slice):
        if label_id <= 0:
            continue
        color = palette[int(label_id) % len(palette)]
        rgb[label_slice == label_id] = (0.6 * rgb[label_slice == label_id] + 0.4 * color).astype(np.uint8)
    ensure_dir(output_path.parent)
    Image.fromarray(rgb).save(output_path)


def build_monai_dataset(
    cases: list[dict[str, Any]],
    dataset_root: Path,
    selected_labels: list[str],
) -> tuple[Path, Path, dict[str, Any]]:
    images_tr = ensure_dir(dataset_root / "imagesTr")
    labels_tr = ensure_dir(dataset_root / "labelsTr")
    images_ts = ensure_dir(dataset_root / "imagesTs")
    labels_ts = ensure_dir(dataset_root / "labelsTs")

    training_entries: list[dict[str, str]] = []
    validation_entries: list[dict[str, str]] = []
    testing_entries: list[dict[str, str]] = []

    # 演示流水线默认留最后一个样本做验证/测试，其余样本全部进训练集，保持最小可运行配置。
    for index, case in enumerate(cases):
        target_image_name = f"{case['case_id']}.nii.gz"
        target_label_name = f"{case['case_id']}.nii.gz"
        if index < len(cases) - 1:
            image_target = images_tr / target_image_name
            label_target = labels_tr / target_label_name
            split_key = "training"
        else:
            image_target = images_ts / target_image_name
            label_target = labels_ts / target_label_name
            split_key = "validation"

        shutil.copy2(case["image_nifti"], image_target)
        shutil.copy2(case["label_nifti"], label_target)

        entry = {"image": str(image_target.relative_to(dataset_root)), "label": str(label_target.relative_to(dataset_root))}
        if split_key == "training":
            training_entries.append(entry)
        else:
            validation_entries.append(entry)
            testing_entries.append(entry)

    datalist = {
        "description": "TotalSegmentator 伪标签生成的 MONAI 演示数据集",
        "modality": {"0": "MR"},
        "labels": {"background": 0, **{label_name: index for index, label_name in enumerate(selected_labels, start=1)}},
        "training": training_entries,
        "validation": validation_entries,
        "testing": testing_entries,
    }
    dataset_json_path = dataset_root / "dataset.json"
    dataset_json_path.write_text(json.dumps(datalist, ensure_ascii=False, indent=2), encoding="utf-8")
    return dataset_root, dataset_json_path, datalist


def write_nnunet_config(
    config_path: Path,
    dataset_root: Path,
    dataset_json_path: Path,
    work_dir: Path,
    dataset_id: int = 701,
    split_json_path: Path | None = None,
) -> Path:
    payload = {
        "datalist": str(dataset_json_path.resolve()),
        "dataroot": str(dataset_root.resolve()),
        "modality": ["MR"],
        "dataset_name_or_id": dataset_id,
        "nnunet_raw": str((work_dir / "nnunet" / "nnUNet_raw").resolve()),
        "nnunet_preprocessed": str((work_dir / "nnunet" / "nnUNet_preprocessed").resolve()),
        "nnunet_results": str((work_dir / "nnunet" / "nnUNet_results").resolve()),
    }
    if split_json_path is not None:
        payload["split_json"] = str(split_json_path.resolve())
    ensure_dir(config_path.parent)
    config_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return config_path


def build_case_metadata(
    selected_series: list[dict[str, Any]],
    work_dir: Path,
    task: str,
    roi_subset: list[str],
    selected_labels: list[str],
    totalseg_device: str,
    totalseg_fast: bool,
    skip_existing: bool,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for index, series in enumerate(selected_series, start=1):
        case_id = f"case_{index:03d}"
        case_root = ensure_dir(work_dir / "cases" / case_id)
        dicom_dir = case_root / "dicom"
        image_nifti = case_root / "image.nii.gz"
        raw_label_nifti = case_root / f"{task}_raw.nii.gz"
        train_label_nifti = case_root / "label_train.nii.gz"
        overlay_png = case_root / "overlay.png"

        dicom_files = copy_dicom_series(series["dicom_paths"], dicom_dir, skip_existing)
        convert_dicom_series_to_nifti(dicom_files, image_nifti, skip_existing)
        run_totalsegmentator(
            image_path=image_nifti,
            output_path=raw_label_nifti,
            task=task,
            roi_subset=roi_subset,
            device_name=totalseg_device,
            fast=totalseg_fast,
            runtime_dir=work_dir / "runtime",
            skip_existing=skip_existing,
        )
        label_stats = remap_labels(raw_label_nifti, train_label_nifti, task, selected_labels)
        # 先尝试 ROI 子集是为了演示速度；如果结果全空，再回退到全标签推理，避免把可用样本误判成空标签。
        if sum(label_stats.values()) == 0 and roi_subset:
            run_totalsegmentator(
                image_path=image_nifti,
                output_path=raw_label_nifti,
                task=task,
                roi_subset=[],
                device_name=totalseg_device,
                fast=totalseg_fast,
                runtime_dir=work_dir / "runtime",
                skip_existing=False,
            )
            label_stats = remap_labels(raw_label_nifti, train_label_nifti, task, selected_labels)
        create_overlay_preview(image_nifti, train_label_nifti, overlay_png)

        cases.append(
            {
                "case_id": case_id,
                "study_id": series["study_id"],
                "series_uid": series["series_uid"],
                "series_description": series["series_description"],
                "body_part_examined": series["body_part_examined"],
                "dicom_dir": dicom_dir,
                "image_nifti": image_nifti,
                "raw_label_nifti": raw_label_nifti,
                "label_nifti": train_label_nifti,
                "overlay_png": overlay_png,
                "label_stats": label_stats,
                "file_count": series["file_count"],
            }
        )
    return cases


def run_subprocess(command: list[str], extra_env: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    subprocess.run(command, check=True, env=env)


def train_unet(args: argparse.Namespace, dataset_root: Path, dataset_json_path: Path, num_classes: int) -> Path:
    output_dir = args.work_dir / "unet3d_run"
    command = [
        sys.executable,
        "-m",
        "task_yixue.train_unet3d",
        "--dataset-root",
        str(dataset_root),
        "--dataset-json",
        str(dataset_json_path),
        "--val-key",
        "validation",
        "--output-dir",
        str(output_dir),
        "--max-epochs",
        str(args.unet_epochs),
        "--batch-size",
        str(args.unet_batch_size),
        "--num-samples",
        str(args.unet_num_samples),
        "--out-channels",
        str(num_classes),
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
    # 演示场景关闭 torch compile，减少 nnU-Net 在小样本短跑时的额外编译开销和兼容问题。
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
    predict_output_dir = nnunet_work_dir / "predictions" / args.nnunet_config
    predict_cmd = [
        sys.executable,
        "-m",
        "task_yixue.run_nnunet",
        "--input-config",
        str(nnunet_config_path),
        "--mode",
        "predict",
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
        "--predict-output-dir",
        str(predict_output_dir),
    ]
    run_subprocess(prepare_cmd)
    run_subprocess(train_cmd)
    run_subprocess(predict_cmd)
    return {"work_dir": nnunet_work_dir, "predict_output_dir": predict_output_dir}


def write_pipeline_report(
    path: Path,
    args: argparse.Namespace,
    cases: list[dict[str, Any]],
    dataset_json_path: Path,
    nnunet_config_path: Path,
    unet_output_dir: Path | None,
    nnunet_outputs: dict[str, Path] | None,
) -> None:
    lines = [
        "# 伪标签训练流水线报告",
        "",
        "## 配置",
        "",
        f"- TotalSegmentator task: `{args.task}`",
        f"- ROI subset: `{args.roi_subset}`",
        f"- 训练标签: `{args.selected_labels}`",
        f"- 工作目录: `{args.work_dir}`",
        "",
        "## 选中序列",
        "",
    ]
    for case in cases:
        lines.append(
            f"- `{case['case_id']}` `{case['study_id']}` `{case['series_description']}` "
            f"`{case['body_part_examined']}` `DICOM={case['file_count']}` `stats={case['label_stats']}`"
        )
    lines.extend(
        [
            "",
            "## 数据集",
            "",
            f"- MONAI dataset: `{dataset_json_path}`",
            f"- nnU-Net config: `{nnunet_config_path}`",
        ]
    )
    if unet_output_dir is not None:
        lines.append(f"- 3D U-Net 输出: `{unet_output_dir}`")
    if nnunet_outputs is not None:
        lines.append(f"- nnU-Net 工作目录: `{nnunet_outputs['work_dir']}`")
        lines.append(f"- nnU-Net 推理输出: `{nnunet_outputs['predict_output_dir']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {args.data_dir}")

    args.work_dir = ensure_dir(args.work_dir)
    selected_series = select_series(
        data_dir=args.data_dir,
        max_studies=args.max_studies,
        max_series_per_study=args.max_series_per_study,
        preferred_body_parts=tuple(args.preferred_body_parts),
    )
    write_json(args.work_dir / "selected_series.json", {"selected_series": selected_series})

    cases = build_case_metadata(
        selected_series=selected_series,
        work_dir=args.work_dir,
        task=args.task,
        roi_subset=args.roi_subset,
        selected_labels=args.selected_labels,
        totalseg_device=args.totalseg_device,
        totalseg_fast=args.totalseg_fast,
        skip_existing=args.skip_existing,
    )
    write_json(args.work_dir / "cases.json", {"cases": cases})

    dataset_root, dataset_json_path, datalist = build_monai_dataset(
        cases=cases,
        dataset_root=args.work_dir / "monai_dataset",
        selected_labels=args.selected_labels,
    )
    write_json(args.work_dir / "monai_dataset" / "dataset_export.json", datalist)
    nnunet_config_path = write_nnunet_config(args.work_dir / "configs" / "nnunet_input.yaml", dataset_root, dataset_json_path, args.work_dir)

    unet_output_dir: Path | None = None
    nnunet_outputs: dict[str, Path] | None = None

    if args.train_unet:
        unet_output_dir = train_unet(args, dataset_root, dataset_json_path, len(args.selected_labels) + 1)

    if args.train_nnunet:
        nnunet_outputs = train_nnunet(args, nnunet_config_path)

    write_pipeline_report(
        path=args.work_dir / "pipeline_report.md",
        args=args,
        cases=cases,
        dataset_json_path=dataset_json_path,
        nnunet_config_path=nnunet_config_path,
        unet_output_dir=unet_output_dir,
        nnunet_outputs=nnunet_outputs,
    )

    print(f"伪标签病例数: {len(cases)}")
    print(f"MONAI 数据集: {dataset_json_path}")
    print(f"nnU-Net 配置: {nnunet_config_path}")
    if unet_output_dir is not None:
        print(f"3D U-Net 输出: {unet_output_dir}")
    if nnunet_outputs is not None:
        print(f"nnU-Net 推理输出: {nnunet_outputs['predict_output_dir']}")


if __name__ == "__main__":
    main()
