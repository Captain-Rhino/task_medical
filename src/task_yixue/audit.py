from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from PIL import Image


SEGMENTATION_UIDS = {
    "1.2.840.10008.5.1.4.1.1.66.4": "DICOM SEG",
    "1.2.840.10008.5.1.4.1.1.66.5": "Surface Segmentation",
    "1.2.840.10008.5.1.4.1.1.481.1": "RT Image",
    "1.2.840.10008.5.1.4.1.1.481.3": "RT Structure Set",
}
LABEL_EXTENSIONS = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd", ".png", ".bmp")
LABEL_HINTS = ("label", "labels", "mask", "masks", "seg", "segmentation", "annotation", "roi")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="审计原始 DICOM 数据是否可用于 MONAI 分割训练。")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="原始数据目录。")
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("reports/raw_data_audit.json"),
        help="JSON 审计报告输出路径。",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=Path("reports/raw_data_audit.md"),
        help="Markdown 审计报告输出路径。",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=Path("outputs/previews"),
        help="预览图输出目录。",
    )
    parser.add_argument("--preview-limit", type=int, default=4, help="最多输出多少个序列预览。")
    return parser.parse_args()


def sanitize(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", value.strip())
    return value.strip("_") or "unknown"


def read_dicom_header(path: Path) -> pydicom.dataset.FileDataset:
    tags = [
        "SOPClassUID",
        "Modality",
        "SeriesInstanceUID",
        "SeriesDescription",
        "ProtocolName",
        "BodyPartExamined",
        "Rows",
        "Columns",
        "PixelSpacing",
        "SliceThickness",
        "ImagePositionPatient",
        "ImageOrientationPatient",
        "InstanceNumber",
    ]
    return pydicom.dcmread(path, stop_before_pixels=True, force=True, specific_tags=tags)


def read_pixel_array(path: Path) -> np.ndarray:
    ds = pydicom.dcmread(path, force=True)
    array = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return array * slope + intercept


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, Counter):
        return {str(k): v for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    return value


def looks_like_label_file(path: Path) -> bool:
    lower = path.name.lower()
    suffix = "".join(path.suffixes[-2:]).lower() if len(path.suffixes) >= 2 else path.suffix.lower()
    return suffix in LABEL_EXTENSIONS and any(token in lower for token in LABEL_HINTS)


def build_preview(series_files: list[Path], output_path: Path) -> None:
    mid_path = series_files[len(series_files) // 2]
    image = read_pixel_array(mid_path)
    # 预览图只做快速审计，因此使用稳健分位数压缩灰度范围，避免被极端值拉爆对比度。
    lo, hi = np.percentile(image, [1, 99])
    if math.isclose(float(lo), float(hi)):
        lo = float(image.min())
        hi = float(image.max()) if float(image.max()) > float(image.min()) else float(image.min()) + 1.0
    scaled = np.clip((image - lo) / (hi - lo), 0.0, 1.0)
    image_u8 = (scaled * 255.0).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_u8).save(output_path)


def collect_series(data_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    studies: dict[str, dict[str, Any]] = {}
    modality_counter: Counter[str] = Counter()
    sop_counter: Counter[str] = Counter()
    body_counter: Counter[str] = Counter()
    label_files: list[str] = []
    dicom_label_objects: list[dict[str, str]] = []

    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and looks_like_label_file(path):
            label_files.append(str(path))

    for dicom_path in sorted(data_dir.rglob("*.dcm")):
        ds = read_dicom_header(dicom_path)
        study_id = dicom_path.parent.name
        series_uid = str(getattr(ds, "SeriesInstanceUID", "MISSING"))
        modality = str(getattr(ds, "Modality", "MISSING"))
        sop_class_uid = str(getattr(ds, "SOPClassUID", "MISSING"))
        body_part = str(getattr(ds, "BodyPartExamined", "MISSING")).strip() or "MISSING"
        series_description = str(getattr(ds, "SeriesDescription", "MISSING")).strip() or "MISSING"
        protocol_name = str(getattr(ds, "ProtocolName", "MISSING")).strip() or "MISSING"
        rows = int(getattr(ds, "Rows", 0) or 0)
        cols = int(getattr(ds, "Columns", 0) or 0)
        pixel_spacing = tuple(float(v) for v in getattr(ds, "PixelSpacing", []) or [])
        slice_thickness = str(getattr(ds, "SliceThickness", "MISSING"))
        position = tuple(float(v) for v in getattr(ds, "ImagePositionPatient", []) or [])
        orientation = tuple(float(v) for v in getattr(ds, "ImageOrientationPatient", []) or [])
        instance_number = int(getattr(ds, "InstanceNumber", 0) or 0)

        modality_counter[modality] += 1
        sop_counter[sop_class_uid] += 1
        body_counter[body_part] += 1

        study = studies.setdefault(
            study_id,
            {
                "study_id": study_id,
                "series": {},
            },
        )
        # 先按 study，再按 SeriesInstanceUID 聚合，后面才能判断哪些切片能稳定重建为同一体数据。
        series = study["series"].setdefault(
            series_uid,
            {
                "series_uid": series_uid,
                "study_id": study_id,
                "files": [],
                "modality": modality,
                "sop_class_uid": sop_class_uid,
                "body_part_examined": body_part,
                "series_description": series_description,
                "protocol_name": protocol_name,
                "rows": rows,
                "columns": cols,
                "pixel_spacing_values": set(),
                "slice_thickness_values": set(),
                "positions": [],
                "orientations": set(),
            },
        )

        series["files"].append({"path": dicom_path, "instance_number": instance_number, "position": position})
        if pixel_spacing:
            series["pixel_spacing_values"].add(pixel_spacing)
        if slice_thickness:
            series["slice_thickness_values"].add(slice_thickness)
        if position:
            series["positions"].append(position)
        if orientation:
            series["orientations"].add(orientation)

        if sop_class_uid in SEGMENTATION_UIDS or modality in {"SEG", "RTSTRUCT"}:
            dicom_label_objects.append(
                {
                    "path": str(dicom_path),
                    "series_uid": series_uid,
                    "study_id": study_id,
                    "label_type": SEGMENTATION_UIDS.get(sop_class_uid, modality),
                }
            )

    summary = {
        "dicom_file_count": sum(modality_counter.values()),
        "study_count": len(studies),
        "series_count": sum(len(study["series"]) for study in studies.values()),
        "modality_distribution": modality_counter,
        "sop_class_distribution": sop_counter,
        "body_part_distribution": body_counter,
        "label_file_candidates": label_files,
        "dicom_label_objects": dicom_label_objects,
    }
    return studies, summary


def finalize_series(studies: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    study_rows: list[dict[str, Any]] = []
    all_series_rows: list[dict[str, Any]] = []

    for study in sorted(studies.values(), key=lambda item: item["study_id"]):
        series_rows: list[dict[str, Any]] = []
        for raw_series in study["series"].values():
            files_sorted = sorted(
                raw_series["files"],
                key=lambda item: (
                    item["instance_number"],
                    item["position"][2] if len(item["position"]) >= 3 else 0.0,
                    str(item["path"]),
                ),
            )
            positions = [item["position"] for item in files_sorted if item["position"]]
            # 这里只做保守的 3D 候选判定，避免把 scout、缺 slice 位置或方向不一致的序列误当成体数据。
            volume_candidate = (
                len(files_sorted) >= 8
                and raw_series["rows"] > 0
                and raw_series["columns"] > 0
                and len(positions) == len(files_sorted)
                and len(raw_series["orientations"]) == 1
            )
            row = {
                "study_id": raw_series["study_id"],
                "series_uid": raw_series["series_uid"],
                "file_count": len(files_sorted),
                "modality": raw_series["modality"],
                "sop_class_uid": raw_series["sop_class_uid"],
                "body_part_examined": raw_series["body_part_examined"],
                "series_description": raw_series["series_description"],
                "protocol_name": raw_series["protocol_name"],
                "shape_2d": [raw_series["rows"], raw_series["columns"]],
                "pixel_spacing_values": [list(v) for v in sorted(raw_series["pixel_spacing_values"])],
                "slice_thickness_values": sorted(raw_series["slice_thickness_values"]),
                "image_position_count": len(positions),
                "orientation_count": len(raw_series["orientations"]),
                "volume_candidate": volume_candidate,
                "dicom_paths": [str(item["path"]) for item in files_sorted],
            }
            series_rows.append(row)
            all_series_rows.append(row)

        series_rows.sort(key=lambda item: (-item["file_count"], item["series_description"], item["series_uid"]))
        study_rows.append(
            {
                "study_id": study["study_id"],
                "series_count": len(series_rows),
                "dicom_file_count": sum(item["file_count"] for item in series_rows),
                "volume_candidate_count": sum(1 for item in series_rows if item["volume_candidate"]),
                "body_parts": sorted({item["body_part_examined"] for item in series_rows}),
                "modalities": sorted({item["modality"] for item in series_rows}),
                "series": series_rows,
            }
        )

    return study_rows, all_series_rows


def build_report(data_dir: Path, preview_limit: int, preview_dir: Path) -> dict[str, Any]:
    studies, summary = collect_series(data_dir)
    study_rows, all_series_rows = finalize_series(studies)
    preview_outputs: list[str] = []

    for study in study_rows:
        if len(preview_outputs) >= preview_limit:
            break
        # 审计预览优先挑可重建的体序列，避免输出大量单张定位像或无意义的局部图。
        candidates = [row for row in study["series"] if row["volume_candidate"]]
        if not candidates:
            continue
        series_row = candidates[0]
        output_path = preview_dir / (
            f"{series_row['study_id']}_{sanitize(series_row['series_description'])}_{sanitize(series_row['series_uid'])}.png"
        )
        build_preview([Path(path) for path in series_row["dicom_paths"]], output_path)
        preview_outputs.append(str(output_path))

    blockers: list[str] = []
    risks: list[str] = []

    # 这里的判断目标是回答“能不能直接做监督分割训练”，所以阻塞项只保留会中断该任务的硬条件。
    if not summary["dicom_label_objects"] and not summary["label_file_candidates"]:
        blockers.append("当前数据集中没有任何可用于监督分割训练的标签文件或结构化分割对象。")
    if len(summary["body_part_distribution"]) > 1:
        blockers.append("当前数据同时混有 ABDOMEN 与 PELVIS 两类解剖区域，尚未定义统一分割任务。")
    if summary["study_count"] < 10:
        risks.append("病例数只有 4 例，就算后续补齐标签，也只适合流程演示或过拟合检查，不适合稳定建模。")
    if not any(row["volume_candidate"] for row in all_series_rows):
        blockers.append("没有检测到可稳定重建的 3D 体序列。")
    if len({row["series_description"] for row in all_series_rows}) > 8:
        risks.append("序列类型较杂，后续需要先明确单任务、单模态或固定多模态组合。")

    verdict = {
        "can_reconstruct_3d_volumes": any(row["volume_candidate"] for row in all_series_rows),
        "has_supervised_labels": bool(summary["dicom_label_objects"] or summary["label_file_candidates"]),
        "can_train_monai_unet3d_now": not blockers,
        "can_train_monai_nnunet_now": not blockers,
    }

    return {
        "data_dir": str(data_dir),
        "summary": json_safe(summary),
        "studies": json_safe(study_rows),
        "preview_outputs": preview_outputs,
        "blockers": blockers,
        "risks": risks,
        "verdict": verdict,
    }


def markdown_report(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# 原始数据审计报告",
        "",
        "## 判断",
        "",
        f"- 是否可重建 3D 体数据：`{report['verdict']['can_reconstruct_3d_volumes']}`",
        f"- 是否存在监督标签：`{report['verdict']['has_supervised_labels']}`",
        f"- 是否可直接训练 MONAI 3D U-Net：`{report['verdict']['can_train_monai_unet3d_now']}`",
        f"- 是否可直接训练 MONAI nnU-Net：`{report['verdict']['can_train_monai_nnunet_now']}`",
        "",
        "## 总览",
        "",
        f"- 病例目录数：`{summary['study_count']}`",
        f"- DICOM 文件数：`{summary['dicom_file_count']}`",
        f"- 序列数：`{summary['series_count']}`",
        f"- 模态分布：`{summary['modality_distribution']}`",
        f"- SOP Class 分布：`{summary['sop_class_distribution']}`",
        f"- 解剖部位分布：`{summary['body_part_distribution']}`",
        "",
        "## 阻塞项",
        "",
    ]
    if report["blockers"]:
        lines.extend([f"- {item}" for item in report["blockers"]])
    else:
        lines.append("- 无")

    lines.extend(["", "## 风险", ""])
    if report["risks"]:
        lines.extend([f"- {item}" for item in report["risks"]])
    else:
        lines.append("- 无")

    lines.extend(["", "## 病例明细", ""])
    for study in report["studies"]:
        lines.append(
            f"- `{study['study_id']}`: `DICOM={study['dicom_file_count']}` `Series={study['series_count']}` "
            f"`3D候选={study['volume_candidate_count']}` `BodyPart={study['body_parts']}`"
        )

    lines.extend(["", "## 预览输出", ""])
    if report["preview_outputs"]:
        lines.extend([f"- `{path}`" for path in report["preview_outputs"]])
    else:
        lines.append("- 未生成预览图")

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if not args.data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {args.data_dir}")

    report = build_report(args.data_dir, args.preview_limit, args.preview_dir)

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")

    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(markdown_report(report), encoding="utf-8")

    print(f"病例目录数: {report['summary']['study_count']}")
    print(f"DICOM 文件数: {report['summary']['dicom_file_count']}")
    print(f"序列数: {report['summary']['series_count']}")
    print(f"监督标签存在: {report['verdict']['has_supervised_labels']}")
    print(f"可直接训练 3D U-Net: {report['verdict']['can_train_monai_unet3d_now']}")
    print(f"可直接训练 nnU-Net: {report['verdict']['can_train_monai_nnunet_now']}")
    if report["blockers"]:
        print("阻塞项:")
        for blocker in report["blockers"]:
            print(f"- {blocker}")
    print(f"JSON 报告: {args.report_json}")
    print(f"Markdown 报告: {args.report_md}")


if __name__ == "__main__":
    main()
