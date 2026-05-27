from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

# 兼容 MONAI 及其依赖库在部分 Linux 环境下的动态链接加载顺序。
os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
# 把 matplotlib 缓存绑定到工作区，避免回落到不可写的 HOME 配置目录。
os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".cache" / "matplotlib").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import torch
from PIL import Image
from monai.data import DataLoader, Dataset, decollate_batch, load_decathlon_datalist
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from monai.transforms import (
    Activations,
    AsDiscrete,
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    Spacingd,
)

from task_yixue.visualization import build_prediction_preview, load_label_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 MONAI 训练 3D U-Net 分割模型。")
    parser.add_argument("--mode", choices=["train", "predict"], default="train", help="执行模式。")
    parser.add_argument("--dataset-root", type=Path, required=True, help="数据集根目录。")
    parser.add_argument("--dataset-json", type=Path, required=True, help="decathlon 风格 datalist JSON。")
    parser.add_argument("--train-key", default="training", help="训练集 key。")
    parser.add_argument("--val-key", default="validation", help="验证集 key。")
    parser.add_argument("--predict-key", default="validation", help="推理导出使用的数据集 key。")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unet3d_run"), help="输出目录。")
    parser.add_argument("--check-only", action="store_true", help="只校验数据集结构，不启动训练。")
    parser.add_argument("--max-epochs", type=int, default=20, help="训练轮数。")
    parser.add_argument("--val-interval", type=int, default=1, help="验证间隔。")
    parser.add_argument("--batch-size", type=int, default=1, help="训练 batch size。")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker 数。")
    parser.add_argument("--cache-rate", type=float, default=0.0, help="预留参数，当前脚本未使用缓存。")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="学习率。")
    parser.add_argument("--in-channels", type=int, default=1, help="输入通道数。")
    parser.add_argument("--out-channels", type=int, default=2, help="输出类别数，默认背景+前景。")
    parser.add_argument("--auto-out-channels", action="store_true", help="从标签最大值自动推断输出类别数。")
    parser.add_argument("--channels", type=int, nargs="+", default=(16, 32, 64, 128, 256), help="UNet 各层通道数。")
    parser.add_argument("--strides", type=int, nargs="+", default=(2, 2, 2, 2), help="UNet 各层下采样步长。")
    parser.add_argument("--num-samples", type=int, default=2, help="每个样本随机裁剪块数。")
    parser.add_argument("--sw-batch-size", type=int, default=2, help="滑窗推理 batch size。")
    parser.add_argument("--roi-size", type=int, nargs=3, default=(96, 96, 96), help="训练块大小。")
    parser.add_argument("--spacing", type=float, nargs=3, default=(1.0, 1.0, 1.0), help="重采样 spacing。")
    parser.add_argument("--checkpoint-path", type=Path, default=None, help="predict 模式使用的模型权重，默认读取 output-dir/best_metric_model.pt。")
    parser.add_argument(
        "--save-visualizations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="导出预测时是否同时输出三视图和二维切片预览。",
    )
    parser.add_argument("--preview-slices-per-axis", type=int, default=3, help="每个方向最多输出多少张二维切片。")
    return parser.parse_args()


def ensure_runtime_dirs(output_dir: Path) -> None:
    # 训练过程里可能间接触发 matplotlib 导入，把缓存目录绑定到输出目录可以避免写到用户 HOME。
    cache_dir = output_dir / ".cache" / "matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))


def read_datalist(dataset_json: Path, dataset_root: Path, section: str) -> list[dict[str, Any]]:
    if not dataset_json.exists():
        raise FileNotFoundError(f"datalist 不存在: {dataset_json}")
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset_root 不存在: {dataset_root}")
    return load_decathlon_datalist(str(dataset_json), True, section, base_dir=str(dataset_root))


def validate_entry_path(value: Any, field_name: str) -> list[Path]:
    if isinstance(value, str):
        return [Path(value)]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return [Path(item) for item in value]
    raise ValueError(f"{field_name} 必须是字符串或字符串列表，当前值为: {value!r}")


def validate_dataset_entries(entries: list[dict[str, Any]], section_name: str) -> None:
    if not entries:
        raise ValueError(f"{section_name} 为空，无法训练。")

    for index, entry in enumerate(entries):
        if "image" not in entry or "label" not in entry:
            raise ValueError(f"{section_name}[{index}] 缺少 image 或 label 字段: {json.dumps(entry, ensure_ascii=False)}")
        image_paths = validate_entry_path(entry["image"], "image")
        label_paths = validate_entry_path(entry["label"], "label")
        for path in image_paths + label_paths:
            if not path.exists():
                raise FileNotFoundError(f"{section_name}[{index}] 文件不存在: {path}")
        for path in label_paths:
            nib.load(str(path))


def strip_nii_suffix(value: str) -> str:
    name = Path(value).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return Path(value).stem


def infer_out_channels_from_metadata(dataset_json: Path) -> int:
    label_names = load_label_names(dataset_json)
    return max(label_names.keys(), default=0) + 1


def infer_out_channels(entries: list[dict[str, Any]]) -> int:
    max_label_value = 0
    # 这里按标签最大值推断类别数，前提是前面已经把标签重映射成连续 ID。
    for entry in entries:
        for path in validate_entry_path(entry["label"], "label"):
            label = nib.load(str(path)).get_fdata()
            max_label_value = max(max_label_value, int(np.max(label)))
    return max_label_value + 1


def build_transforms(args: argparse.Namespace) -> tuple[Compose, Compose]:
    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=args.spacing, mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=tuple(args.roi_size),
                pos=1,
                neg=1,
                num_samples=args.num_samples,
                image_key="image",
                image_threshold=0.0,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
            EnsureTyped(keys=["image", "label"]),
        ]
    )
    val_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=args.spacing, mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            EnsureTyped(keys=["image", "label"]),
        ]
    )
    return train_transforms, val_transforms


def build_model(args: argparse.Namespace, device: torch.device) -> UNet:
    return UNet(
        spatial_dims=3,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        channels=tuple(args.channels),
        strides=tuple(args.strides),
        num_res_units=2,
    ).to(device)


def extract_affine(meta_tensor: torch.Tensor) -> np.ndarray:
    affine = getattr(meta_tensor, "affine", None)
    if affine is None:
        return np.eye(4, dtype=np.float64)
    if isinstance(affine, torch.Tensor):
        affine_np = affine.detach().cpu().numpy()
    else:
        affine_np = np.asarray(affine)
    if affine_np.ndim == 3:
        affine_np = affine_np[0]
    return np.asarray(affine_np, dtype=np.float64)


def extract_filename(meta_tensor: torch.Tensor, fallback_name: str) -> str:
    filename = getattr(meta_tensor, "meta", {}).get("filename_or_obj")
    if isinstance(filename, (list, tuple)):
        filename = filename[0]
    return str(filename) if filename else fallback_name


def save_nifti(array: np.ndarray, affine: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine), str(output_path))


def export_prediction_artifacts(
    model: UNet,
    args: argparse.Namespace,
    entries: list[dict[str, Any]],
    section_name: str,
    device: torch.device,
) -> Path:
    _, val_transforms = build_transforms(args)
    dataset = Dataset(data=entries, transform=val_transforms)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    label_names = load_label_names(args.dataset_json)
    output_root = args.output_dir / "predictions" / section_name
    summary: list[dict[str, Any]] = []

    model.eval()
    with torch.no_grad():
        for index, batch_data in enumerate(loader, start=1):
            image_meta = batch_data["image"]
            image_inputs = image_meta.to(device)
            outputs = sliding_window_inference(
                image_inputs,
                roi_size=tuple(args.roi_size),
                sw_batch_size=args.sw_batch_size,
                predictor=model,
            )
            pred_mask = torch.argmax(outputs[0], dim=0).detach().cpu().numpy().astype(np.uint8)
            image_np = batch_data["image"][0, 0].detach().cpu().numpy().astype(np.float32)
            affine = extract_affine(batch_data["image"])
            source_name = extract_filename(batch_data["image"], f"case_{index:03d}.nii.gz")
            case_name = strip_nii_suffix(source_name)
            case_dir = output_root / case_name
            image_path = case_dir / "image_preprocessed.nii.gz"
            pred_path = case_dir / "prediction.nii.gz"
            save_nifti(image_np, affine, image_path)
            save_nifti(pred_mask, affine, pred_path)

            result: dict[str, Any] = {
                "case_name": case_name,
                "source_image": source_name,
                "image_nifti": str(image_path),
                "prediction_nifti": str(pred_path),
            }

            if "label" in batch_data:
                label_np = batch_data["label"][0, 0].detach().cpu().numpy().astype(np.uint8)
                label_path = case_dir / "reference_label.nii.gz"
                save_nifti(label_np, affine, label_path)
                result["reference_label_nifti"] = str(label_path)

            if args.save_visualizations:
                preview_manifest = build_prediction_preview(
                    image_path=image_path,
                    label_path=pred_path,
                    output_dir=case_dir / "visualizations",
                    label_names=label_names,
                    max_slices_per_axis=args.preview_slices_per_axis,
                )
                result["visualization"] = preview_manifest

            summary.append(result)

    summary_path = output_root / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"section": section_name, "cases": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_root


def resolve_checkpoint_path(args: argparse.Namespace) -> Path:
    return args.checkpoint_path or (args.output_dir / "best_metric_model.pt")


def load_checkpoint(model: UNet, checkpoint_path: Path, device: torch.device) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"模型权重不存在: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)


def save_demo_prediction(
    output_dir: Path,
    image_tensor: torch.Tensor,
    pred_tensor: torch.Tensor,
    label_tensor: torch.Tensor,
) -> None:
    image_np = image_tensor[0].detach().cpu().numpy()
    pred_np = pred_tensor.detach().cpu().numpy()
    label_np = label_tensor.detach().cpu().numpy()

    # 演示图只输出中心切片叠加，便于快速确认推理是否真的产生了器官区域。
    center = image_np.shape[-1] // 2
    image_slice = image_np[:, :, center]
    pred_slice = pred_np[:, :, center]
    label_slice = label_np[:, :, center]

    lo, hi = np.percentile(image_slice, [1, 99])
    if float(hi) <= float(lo):
        hi = float(lo) + 1.0
    image_u8 = (np.clip((image_slice - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([image_u8, image_u8, image_u8], axis=-1)
    rgb[pred_slice > 0] = [255, 0, 0]
    rgb[label_slice > 0] = [0, 255, 0]

    preview_dir = output_dir / "demo"
    preview_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(preview_dir / "prediction_overlay_center_slice.png")


def write_summary(
    output_dir: Path,
    train_count: int,
    val_count: int,
    args: argparse.Namespace,
    best_metric: float,
    best_metric_epoch: int,
) -> None:
    # 训练总结单独落盘，后续汇总脚本无需再解析 stdout。
    payload = {
        "train_count": train_count,
        "val_count": val_count,
        "out_channels": args.out_channels,
        "max_epochs": args.max_epochs,
        "roi_size": list(args.roi_size),
        "spacing": list(args.spacing),
        "best_metric": float(best_metric),
        "best_metric_epoch": int(best_metric_epoch),
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_runtime_dirs(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "predict":
        predict_entries = read_datalist(args.dataset_json, args.dataset_root, args.predict_key)
        validate_dataset_entries(predict_entries, args.predict_key)
        args.out_channels = infer_out_channels_from_metadata(args.dataset_json)
        print(f"推理样本数: {len(predict_entries)}")
        print(f"输出类别数: {args.out_channels}")
        print(f"输出目录: {args.output_dir}")
        if args.check_only:
            print("数据集结构校验通过。")
            return
        model = build_model(args, device)
        load_checkpoint(model, resolve_checkpoint_path(args), device)
        prediction_root = export_prediction_artifacts(model, args, predict_entries, args.predict_key, device)
        print(f"MONAI 3D U-Net 推理输出: {prediction_root}")
        return

    train_entries = read_datalist(args.dataset_json, args.dataset_root, args.train_key)
    val_entries = read_datalist(args.dataset_json, args.dataset_root, args.val_key)
    validate_dataset_entries(train_entries, args.train_key)
    validate_dataset_entries(val_entries, args.val_key)

    if args.auto_out_channels:
        args.out_channels = infer_out_channels(train_entries + val_entries)

    print(f"训练样本数: {len(train_entries)}")
    print(f"验证样本数: {len(val_entries)}")
    print(f"输出类别数: {args.out_channels}")
    print(f"输出目录: {args.output_dir}")

    if args.check_only:
        print("数据集结构校验通过。")
        return

    train_transforms, val_transforms = build_transforms(args)
    train_ds = Dataset(data=train_entries, transform=train_transforms)
    val_ds = Dataset(data=val_entries, transform=val_transforms)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    model = build_model(args, device)
    loss_function = DiceCELoss(to_onehot_y=args.out_channels > 1, softmax=args.out_channels > 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post_pred = Compose([Activations(softmax=True), AsDiscrete(argmax=True, to_onehot=args.out_channels)])
    post_label = Compose([AsDiscrete(to_onehot=args.out_channels)])

    best_metric = -1.0
    best_metric_epoch = -1

    for epoch in range(args.max_epochs):
        model.train()
        epoch_loss = 0.0
        step = 0
        for batch_data in train_loader:
            step += 1
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        epoch_loss /= max(step, 1)
        print(f"epoch {epoch + 1}/{args.max_epochs} - loss: {epoch_loss:.4f}")

        if (epoch + 1) % args.val_interval != 0:
            continue

        model.eval()
        with torch.no_grad():
            first_demo_saved = False
            for val_data in val_loader:
                val_inputs = val_data["image"].to(device)
                val_labels = val_data["label"].to(device)
                val_outputs = sliding_window_inference(
                    val_inputs,
                    roi_size=tuple(args.roi_size),
                    sw_batch_size=args.sw_batch_size,
                    predictor=model,
                )
                val_outputs_list = [post_pred(item) for item in decollate_batch(val_outputs)]
                val_labels_list = [post_label(item) for item in decollate_batch(val_labels)]
                dice_metric(y_pred=val_outputs_list, y=val_labels_list)

                # 只保存第一例验证样本的预览，避免每轮都生成大量 PNG。
                if not first_demo_saved:
                    pred_mask = torch.argmax(val_outputs[0], dim=0)
                    label_mask = val_labels[0, 0]
                    image_tensor = val_inputs[0]
                    save_demo_prediction(args.output_dir, image_tensor, pred_mask, label_mask)
                    first_demo_saved = True

            metric = float(dice_metric.aggregate().item())
            dice_metric.reset()
            print(f"validation dice: {metric:.4f}")

            if metric > best_metric:
                best_metric = metric
                best_metric_epoch = epoch + 1
                torch.save(model.state_dict(), args.output_dir / "best_metric_model.pt")
                print(f"保存最佳模型到: {args.output_dir / 'best_metric_model.pt'}")

    write_summary(args.output_dir, len(train_entries), len(val_entries), args, best_metric, best_metric_epoch)
    print(f"最佳验证 Dice: {best_metric:.4f} @ epoch {best_metric_epoch}")

    predict_entries = val_entries if args.predict_key == args.val_key else read_datalist(args.dataset_json, args.dataset_root, args.predict_key)
    validate_dataset_entries(predict_entries, args.predict_key)
    checkpoint_path = resolve_checkpoint_path(args)
    if checkpoint_path.exists():
        load_checkpoint(model, checkpoint_path, device)
    prediction_root = export_prediction_artifacts(model, args, predict_entries, args.predict_key, device)
    print(f"MONAI 3D U-Net 推理输出: {prediction_root}")


if __name__ == "__main__":
    main()
