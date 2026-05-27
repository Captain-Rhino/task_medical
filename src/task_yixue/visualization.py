from __future__ import annotations

import colorsys
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw


ORIENTATION_NAMES = {
    0: "Sagittal",
    1: "Coronal",
    2: "Axial",
}


def load_label_names(dataset_json_path: Path) -> dict[int, str]:
    payload = json.loads(dataset_json_path.read_text(encoding="utf-8"))
    labels = payload.get("labels", {})
    if not isinstance(labels, dict):
        raise ValueError(f"labels 字段格式错误: {dataset_json_path}")

    resolved: dict[int, str] = {}
    for key, value in labels.items():
        if isinstance(key, str) and key.isdigit():
            resolved[int(key)] = str(value)
            continue
        if isinstance(value, int):
            resolved[int(value)] = str(key)
            continue
        raise ValueError(f"无法解析 labels 字段: key={key!r}, value={value!r}")
    return resolved


def load_nifti_volume(path: Path, dtype: np.dtype[Any]) -> tuple[np.ndarray, tuple[float, float, float]]:
    nii = nib.load(str(path))
    data = np.asarray(nii.get_fdata(), dtype=dtype)
    if data.ndim == 4:
        # 当前项目是单模态单通道，遇到 4D 时默认只取第一个通道用于预览。
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"仅支持 3D NIfTI 预览，当前维度为 {data.ndim}: {path}")
    spacing = tuple(float(value) for value in nii.header.get_zooms()[:3])
    if len(spacing) != 3:
        raise ValueError(f"无法从 NIfTI 读取 3D spacing: {path}")
    return data, spacing


def build_color_map(label_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    color_map: dict[int, tuple[int, int, int]] = {0: (0, 0, 0)}
    if not label_ids:
        return color_map
    total = max(len(label_ids), 1)
    for index, label_id in enumerate(sorted(label_ids)):
        hue = index / total
        rgb = colorsys.hsv_to_rgb(hue, 0.72, 1.0)
        color_map[label_id] = tuple(int(channel * 255) for channel in rgb)
    return color_map


def choose_primary_index(label: np.ndarray, axis: int) -> int:
    scores = np.count_nonzero(label > 0, axis=tuple(dim for dim in range(3) if dim != axis))
    positive = np.where(scores > 0)[0]
    if len(positive) > 0:
        return int(round((int(positive[0]) + int(positive[-1])) / 2))
    return int(label.shape[axis] // 2)


def choose_slice_indices(label: np.ndarray, axis: int, max_slices: int) -> list[int]:
    scores = np.count_nonzero(label > 0, axis=tuple(dim for dim in range(3) if dim != axis))
    positive = [int(idx) for idx in np.where(scores > 0)[0]]
    if not positive:
        center = int(label.shape[axis] // 2)
        return [center]

    min_gap = max(1, label.shape[axis] // (max_slices * 3))
    ranked = sorted(positive, key=lambda idx: (int(scores[idx]), -abs(idx - (label.shape[axis] // 2))), reverse=True)
    selected: list[int] = []
    for idx in ranked:
        if all(abs(idx - saved) >= min_gap for saved in selected):
            selected.append(idx)
        if len(selected) >= max_slices:
            break

    if not selected:
        selected = [int(np.argmax(scores))]
    return sorted(selected)


def extract_oriented_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    if axis == 0:
        slice_2d = volume[index, :, :]
    elif axis == 1:
        slice_2d = volume[:, index, :]
    else:
        slice_2d = volume[:, :, index]
    return np.flipud(np.rot90(slice_2d))


def get_display_spacing(axis: int, spacing: tuple[float, float, float]) -> tuple[float, float]:
    if axis == 0:
        return spacing[1], spacing[2]
    if axis == 1:
        return spacing[0], spacing[2]
    return spacing[0], spacing[1]


def normalize_image_slice(image_slice: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image_slice, [1, 99])
    if float(hi) <= float(lo):
        hi = float(lo) + 1.0
    scaled = np.clip((image_slice - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def compute_edge_mask(mask: np.ndarray) -> np.ndarray:
    if mask.shape[0] < 3 or mask.shape[1] < 3:
        return mask
    interior = np.zeros_like(mask, dtype=bool)
    interior[1:-1, 1:-1] = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    return mask & ~interior


def overlay_segmentation(
    image_slice: np.ndarray,
    label_slice: np.ndarray,
    color_map: dict[int, tuple[int, int, int]],
) -> np.ndarray:
    gray = normalize_image_slice(image_slice)
    canvas = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    for label_id in sorted(int(value) for value in np.unique(label_slice) if int(value) > 0):
        mask = label_slice == label_id
        color = np.asarray(color_map.get(label_id, (255, 255, 255)), dtype=np.float32)
        canvas[mask] = 0.7 * canvas[mask] + 0.3 * color
        edge_mask = compute_edge_mask(mask)
        canvas[edge_mask] = 0.15 * canvas[edge_mask] + 0.85 * color
    return canvas.astype(np.uint8)


def apply_spacing_scale(image_obj: Image.Image, axis: int, spacing: tuple[float, float, float]) -> Image.Image:
    width_spacing, height_spacing = get_display_spacing(axis, spacing)
    base_spacing = min(spacing)
    width = max(1, int(round(image_obj.width * (width_spacing / base_spacing))))
    height = max(1, int(round(image_obj.height * (height_spacing / base_spacing))))
    return image_obj.resize((width, height), resample=Image.Resampling.BILINEAR)


def render_orthogonal_view(
    image: np.ndarray,
    label: np.ndarray,
    output_path: Path,
    label_names: dict[int, str],
    spacing: tuple[float, float, float],
) -> None:
    label_ids = [int(label_id) for label_id in np.unique(label) if int(label_id) > 0]
    color_map = build_color_map(label_ids)
    panels: list[Image.Image] = []
    panel_titles: list[str] = []

    for axis in (0, 1, 2):
        index = choose_primary_index(label, axis)
        image_slice = extract_oriented_slice(image, axis, index)
        label_slice = extract_oriented_slice(label, axis, index)
        overlay = overlay_segmentation(image_slice, label_slice, color_map)
        panels.append(apply_spacing_scale(Image.fromarray(overlay), axis, spacing))
        panel_titles.append(f"{ORIENTATION_NAMES[axis]} @ {index}")

    margin = 20
    title_height = 24
    legend_width = 260
    panel_height = max(panel.height for panel in panels)
    panel_width_sum = sum(panel.width for panel in panels)
    width = panel_width_sum + margin * 4 + legend_width
    height = panel_height + title_height + margin * 2
    canvas = Image.new("RGB", (width, height), color=(16, 16, 16))
    draw = ImageDraw.Draw(canvas)

    current_x = margin
    for panel, title in zip(panels, panel_titles):
        draw.text((current_x, margin), title, fill=(240, 240, 240))
        panel_y = margin + title_height
        canvas.paste(panel, (current_x, panel_y))
        current_x += panel.width + margin

    legend_x = width - legend_width + 8
    legend_y = margin
    draw.text((legend_x, legend_y), "Labels", fill=(240, 240, 240))
    legend_y += 24
    for label_id in label_ids:
        color = color_map[label_id]
        draw.rectangle((legend_x, legend_y + 2, legend_x + 12, legend_y + 14), fill=color)
        label_name = label_names.get(label_id, f"class_{label_id}")
        draw.text((legend_x + 20, legend_y), f"{label_id}: {label_name}", fill=(230, 230, 230))
        legend_y += 18

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def render_slice_previews(
    image: np.ndarray,
    label: np.ndarray,
    output_dir: Path,
    max_slices_per_axis: int,
    spacing: tuple[float, float, float],
) -> list[str]:
    label_ids = [int(label_id) for label_id in np.unique(label) if int(label_id) > 0]
    color_map = build_color_map(label_ids)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []

    for axis in (0, 1, 2):
        orientation_name = ORIENTATION_NAMES[axis].lower()
        for ordinal, index in enumerate(choose_slice_indices(label, axis, max_slices_per_axis), start=1):
            image_slice = extract_oriented_slice(image, axis, index)
            label_slice = extract_oriented_slice(label, axis, index)
            overlay = overlay_segmentation(image_slice, label_slice, color_map)
            image_obj = apply_spacing_scale(Image.fromarray(overlay), axis, spacing)
            draw = ImageDraw.Draw(image_obj)
            draw.rectangle((0, 0, image_obj.width, 22), fill=(0, 0, 0))
            draw.text((8, 5), f"{ORIENTATION_NAMES[axis]} slice {ordinal} @ {index}", fill=(255, 255, 255))
            output_path = output_dir / f"{orientation_name}_{ordinal:02d}_{index:03d}.png"
            image_obj.save(output_path)
            outputs.append(str(output_path))
    return outputs


def build_prediction_preview(
    image_path: Path,
    label_path: Path,
    output_dir: Path,
    label_names: dict[int, str],
    max_slices_per_axis: int = 3,
) -> dict[str, Any]:
    image, spacing = load_nifti_volume(image_path, np.float32)
    label, _ = load_nifti_volume(label_path, np.float32)
    label = np.rint(label).astype(np.int16)
    orthogonal_path = output_dir / "orthogonal_views_overlay.png"
    slice_dir = output_dir / "slices"

    render_orthogonal_view(image, label, orthogonal_path, label_names, spacing)
    slice_paths = render_slice_previews(image, label, slice_dir, max_slices_per_axis=max_slices_per_axis, spacing=spacing)

    manifest = {
        "image": str(image_path),
        "label": str(label_path),
        "spacing": list(spacing),
        "orthogonal_overlay": str(orthogonal_path),
        "slice_previews": slice_paths,
        "label_ids_present": [int(label_id) for label_id in np.unique(label) if int(label_id) > 0],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
