from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from totalsegmentator.map_to_binary import class_map

from task_yixue.audit import collect_series, finalize_series, json_safe, sanitize
from task_yixue.pseudo_pipeline import convert_dicom_series_to_nifti, run_totalsegmentator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对全量 DICOM 序列运行 TotalSegmentator 全标签，并统计标签存在性。")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="原始数据目录。")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("outputs/totalseg_full_label_audit"),
        help="输出目录。",
    )
    parser.add_argument("--task", default="total_mr", help="TotalSegmentator 任务名。")
    parser.add_argument("--fast", action="store_true", help="使用 TotalSegmentator fast 模式。")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="推理设备。")
    parser.add_argument("--skip-existing", action="store_true", help="已有分割结果时跳过。")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="可选，复用已有 TotalSegmentator 权重目录。",
    )
    parser.add_argument(
        "--home-dir",
        type=Path,
        default=None,
        help="可选，TotalSegmentator HOME 目录。",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def short_uid(uid: str) -> str:
    return uid.split(".")[-1][-12:]


def uid_token(uid: str) -> str:
    # 仅保留 UID 尾段容易撞名，这里额外拼一个短 hash，保证序列目录名稳定且足够短。
    digest = hashlib.sha1(uid.encode("utf-8")).hexdigest()[:8]
    return f"{short_uid(uid)}_{digest}"


def series_key(series: dict[str, Any]) -> str:
    label = sanitize(series["series_description"])[:48] or "series"
    return f"{series['study_id']}__{label}__{uid_token(series['series_uid'])}"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def series_output_root(work_dir: Path, series: dict[str, Any]) -> Path:
    label = sanitize(series["series_description"])[:80]
    return work_dir / "series" / series["study_id"] / f"{label}__{uid_token(series['series_uid'])}"


def legacy_series_output_root(work_dir: Path, series: dict[str, Any]) -> Path:
    label = sanitize(series["series_description"])[:80]
    return work_dir / "series" / series["study_id"] / f"{label}__{short_uid(series['series_uid'])}"


def migrate_legacy_case_root(work_dir: Path, series: dict[str, Any]) -> Path:
    new_root = series_output_root(work_dir, series)
    old_root = legacy_series_output_root(work_dir, series)
    if new_root.exists() or not old_root.exists() or new_root == old_root:
        return new_root

    stats_path = old_root / "series_stats.json"
    if not stats_path.exists():
        return new_root

    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return new_root

    if stats.get("series_uid") != series["series_uid"]:
        return new_root

    # 兼容早期只用 UID 尾段命名的输出目录，避免重复跑已经完成的全量分割。
    ensure_dir(new_root.parent)
    old_root.rename(new_root)
    return new_root


def collect_all_series(data_dir: Path) -> list[dict[str, Any]]:
    studies, _ = collect_series(data_dir)
    _, all_series = finalize_series(studies)
    all_series.sort(key=lambda item: (item["study_id"], item["series_description"], item["series_uid"]))
    return all_series


def load_label_stats(label_path: Path, task: str) -> dict[str, int]:
    label_map = class_map[task]
    arr = np.asarray(nib.load(str(label_path)).get_fdata(), dtype=np.int16)
    present = {}
    # 按实际出现的标签 ID 统计体素数，后续才能区分“模型从未预测到”与“该序列本来就没有该器官”。
    for label_id in np.unique(arr):
        label_id = int(label_id)
        if label_id <= 0:
            continue
        present[label_map[label_id]] = int(np.count_nonzero(arr == label_id))
    return present


def aggregate_results(series_results: list[dict[str, Any]], task: str) -> dict[str, Any]:
    label_presence_count: dict[str, int] = defaultdict(int)
    label_total_voxels: dict[str, int] = defaultdict(int)
    study_presence: dict[str, int] = defaultdict(int)
    series_with_labels = 0
    empty_series: list[str] = []
    empty_series_items: list[dict[str, Any]] = []

    # 汇总维度同时覆盖序列、study、标签体素数，后面训练集构建和审计报告都会直接复用这些统计。
    for item in series_results:
        if item["labels_present"]:
            series_with_labels += 1
            study_presence[item["study_id"]] += 1
            for name, voxels in item["label_stats"].items():
                label_presence_count[name] += 1
                label_total_voxels[name] += int(voxels)
        else:
            empty_series.append(item["series_key"])
            empty_series_items.append(
                {
                    "series_key": item["series_key"],
                    "study_id": item["study_id"],
                    "series_uid": item["series_uid"],
                    "series_description": item["series_description"],
                    "body_part_examined": item["body_part_examined"],
                    "file_count": item["file_count"],
                }
            )

    label_names = sorted(class_map[task].values())
    existing_labels = [name for name in label_names if label_presence_count.get(name, 0) > 0]
    missing_labels = [name for name in label_names if label_presence_count.get(name, 0) == 0]

    return {
        "total_series": len(series_results),
        "series_with_labels": series_with_labels,
        "series_without_labels": len(series_results) - series_with_labels,
        "label_presence_count": dict(sorted(label_presence_count.items(), key=lambda kv: (-kv[1], kv[0]))),
        "label_total_voxels": dict(sorted(label_total_voxels.items(), key=lambda kv: (-kv[1], kv[0]))),
        "study_presence_count": dict(sorted(study_presence.items())),
        "existing_labels": existing_labels,
        "missing_labels": missing_labels,
        "empty_series": empty_series,
        "empty_series_items": empty_series_items,
    }


def build_markdown_report(task: str, aggregate: dict[str, Any], series_results: list[dict[str, Any]]) -> str:
    lines = [
        "# TotalSegmentator 全标签统计报告",
        "",
        "## 总览",
        "",
        f"- TotalSegmentator task: `{task}`",
        f"- 序列总数: `{aggregate['total_series']}`",
        f"- 有标签序列数: `{aggregate['series_with_labels']}`",
        f"- 空标签序列数: `{aggregate['series_without_labels']}`",
        "",
        "## 存在的标签",
        "",
    ]
    if aggregate["existing_labels"]:
        for name in aggregate["existing_labels"]:
            lines.append(
                f"- `{name}`: `series={aggregate['label_presence_count'][name]}` "
                f"`voxels={aggregate['label_total_voxels'][name]}`"
            )
    else:
        lines.append("- 无")

    lines.extend(["", "## 未出现的标签", ""])
    if aggregate["missing_labels"]:
        lines.append("- " + "、".join(f"`{name}`" for name in aggregate["missing_labels"]))
    else:
        lines.append("- 无")

    lines.extend(["", "## 空标签序列", ""])
    if aggregate["empty_series_items"]:
        for item in aggregate["empty_series_items"]:
            lines.append(
                f"- `{item['series_key']}` `{item['series_description']}` "
                f"`{item['body_part_examined']}` `files={item['file_count']}`"
            )
    else:
        lines.append("- 无")

    lines.extend(["", "## 各序列统计", ""])
    for item in series_results:
        lines.append(
            f"- `{item['series_key']}` `{item['series_description']}` `{item['body_part_examined']}` "
            f"`labels={item['labels_present']}`"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if not args.data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {args.data_dir}")

    work_dir = ensure_dir(args.work_dir)
    runtime_dir = ensure_dir(work_dir / "runtime")
    if args.home_dir is not None:
        ensure_dir(args.home_dir)
    if args.weights_dir is not None:
        ensure_dir(args.weights_dir)

    all_series = collect_all_series(args.data_dir)
    write_json(work_dir / "all_series.json", {"series": all_series})

    series_results: list[dict[str, Any]] = []
    for index, series in enumerate(all_series, start=1):
        case_root = migrate_legacy_case_root(work_dir, series)
        image_nifti = case_root / "image.nii.gz"
        label_nifti = case_root / f"{args.task}{'_fast' if args.fast else ''}_full_labels.nii.gz"

        convert_dicom_series_to_nifti([Path(path) for path in series["dicom_paths"]], image_nifti, args.skip_existing)

        run_totalsegmentator(
            image_path=image_nifti,
            output_path=label_nifti,
            task=args.task,
            roi_subset=[],
            device_name=args.device,
            fast=args.fast,
            runtime_dir=runtime_dir,
            skip_existing=args.skip_existing,
            home_dir=args.home_dir,
            weights_dir=args.weights_dir,
        )

        label_stats = load_label_stats(label_nifti, args.task)
        result = {
            "index": index,
            "series_key": series_key(series),
            "study_id": series["study_id"],
            "series_uid": series["series_uid"],
            "series_description": series["series_description"],
            "body_part_examined": series["body_part_examined"],
            "file_count": series["file_count"],
            "image_nifti": str(image_nifti),
            "label_nifti": str(label_nifti),
            "labels_present": sorted(label_stats.keys()),
            "label_stats": dict(sorted(label_stats.items())),
        }
        series_results.append(result)
        write_json(case_root / "series_stats.json", result)
        # 每处理完一个序列就刷新进度文件，长时间批量推理中断后也能直接看到已完成范围。
        write_json(work_dir / "progress.json", {"processed": len(series_results), "series_results": series_results})
        print(f"[{index}/{len(all_series)}] {result['series_key']} labels={len(result['labels_present'])}")

    aggregate = aggregate_results(series_results, args.task)
    summary = {"task": args.task, "fast": args.fast, "aggregate": aggregate, "series_results": series_results}
    write_json(work_dir / "summary.json", summary)
    (work_dir / "summary.md").write_text(build_markdown_report(args.task, aggregate, series_results), encoding="utf-8")

    print(f"序列总数: {aggregate['total_series']}")
    print(f"有标签序列数: {aggregate['series_with_labels']}")
    print(f"空标签序列数: {aggregate['series_without_labels']}")
    print(f"存在标签数: {len(aggregate['existing_labels'])}")
    print(f"汇总 JSON: {work_dir / 'summary.json'}")
    print(f"汇总 Markdown: {work_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
