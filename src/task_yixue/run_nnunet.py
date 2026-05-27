from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
from pathlib import Path
from typing import Any

# 某些 nnU-Net / MONAI 组合在 Linux 下会碰到动态库符号解析问题，这里保持全局加载策略。
os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
# 把 matplotlib 缓存绑定到工作区，避免回落到不可写的 HOME 配置目录。
os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".cache" / "matplotlib").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import torch
import yaml
from monai.data import load_decathlon_datalist

from task_yixue.visualization import build_prediction_preview, load_label_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="通过 MONAI 与 nnUNetV2 运行 nnU-Net。")
    parser.add_argument("--input-config", type=Path, required=True, help="MONAI nnUNet 输入 YAML。")
    parser.add_argument(
        "--mode",
        choices=["run", "prepare", "convert_dataset", "plan_and_process", "train", "validate", "predict", "visualize"],
        default="run",
        help="执行模式。",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/nnunet_run"), help="工作目录。")
    parser.add_argument("--trainer-class-name", default="nnUNetTrainer", help="nnU-Net trainer class。")
    parser.add_argument("--check-only", action="store_true", help="只校验配置和数据结构，不执行工作流。")
    parser.add_argument("--configs", nargs="*", default=["3d_fullres"], help="nnU-Net 配置，如 2d、3d_fullres。")
    parser.add_argument("--fold", default="0", help="训练/验证 fold。")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="训练或推理设备，auto 表示优先 CUDA，其次 MPS，最后 CPU。",
    )
    parser.add_argument("--n-proc", type=int, default=1, help="预处理进程数。")
    parser.add_argument("--gpu-memory-target", type=float, default=8.0, help="实验规划的目标显存。")
    parser.add_argument("--predict-source", type=Path, default=None, help="推理输入目录，默认使用 nnU-Net raw 的 imagesTs。")
    parser.add_argument(
        "--predict-output-dir",
        type=Path,
        default=None,
        help="推理输出目录，默认放在工作目录下的 predictions/<configuration>。",
    )
    parser.add_argument("--checkpoint-name", default="checkpoint_final.pth", help="推理使用的 checkpoint 名称。")
    parser.add_argument("--demo-train-iters", type=int, default=20, help="演示 trainer 每个 epoch 的训练 iteration 数。")
    parser.add_argument("--demo-val-iters", type=int, default=10, help="演示 trainer 每个 epoch 的验证 iteration 数。")
    parser.add_argument(
        "--save-visualizations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="predict 完成后是否自动输出三视图和二维切片预览。",
    )
    parser.add_argument("--visualization-output-dir", type=Path, default=None, help="可视化输出根目录。")
    parser.add_argument("--preview-slices-per-axis", type=int, default=3, help="每个方向最多输出多少张二维切片。")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"nnU-Net 配置不存在: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"nnU-Net 配置格式错误，必须是 YAML mapping: {path}")
    return data


def resolve_config_paths(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    resolved = dict(config)
    for key in ("datalist", "dataroot", "nnunet_raw", "nnunet_preprocessed", "nnunet_results", "split_json"):
        if key in resolved:
            raw = Path(str(resolved[key]))
            resolved[key] = str(raw if raw.is_absolute() else (config_path.parent / raw).resolve())
    return resolved


def validate_entry_path(value: Any, field_name: str) -> list[Path]:
    if isinstance(value, str):
        return [Path(value)]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return [Path(item) for item in value]
    raise ValueError(f"{field_name} 必须是字符串或字符串列表，当前值为: {value!r}")


def validate_config(config: dict[str, Any]) -> None:
    for key in ("datalist", "dataroot", "modality", "dataset_name_or_id"):
        if key not in config:
            raise ValueError(f"nnU-Net 配置缺少必填字段: {key}")

    datalist = Path(str(config["datalist"]))
    dataroot = Path(str(config["dataroot"]))
    if not datalist.exists():
        raise FileNotFoundError(f"datalist 不存在: {datalist}")
    if not dataroot.exists():
        raise FileNotFoundError(f"dataroot 不存在: {dataroot}")
    if "split_json" in config and not Path(str(config["split_json"])).exists():
        raise FileNotFoundError(f"split_json 不存在: {config['split_json']}")

    train_entries = load_decathlon_datalist(str(datalist), True, "training", base_dir=str(dataroot))
    if not train_entries:
        raise ValueError("datalist.training 为空，nnU-Net 无法训练。")

    for index, entry in enumerate(train_entries):
        if "image" not in entry or "label" not in entry:
            raise ValueError(f"training[{index}] 缺少 image 或 label 字段: {json.dumps(entry, ensure_ascii=False)}")
        for path in validate_entry_path(entry["image"], "image") + validate_entry_path(entry["label"], "label"):
            if not path.exists():
                raise FileNotFoundError(f"training[{index}] 文件不存在: {path}")


def apply_nnunet_env(config: dict[str, Any]) -> None:
    for config_key, env_key in (
        ("nnunet_raw", "nnUNet_raw"),
        ("nnunet_preprocessed", "nnUNet_preprocessed"),
        ("nnunet_results", "nnUNet_results"),
    ):
        path = Path(str(config[config_key]))
        path.mkdir(parents=True, exist_ok=True)
        os.environ[env_key] = str(path)


def import_nnunet_components() -> dict[str, Any]:
    # 这些模块在 import 时会缓存 nnUNet 路径；先把环境变量同步回模块级常量，避免路径仍指向旧值。
    nnunet_paths = importlib.import_module("nnunetv2.paths")
    nnunet_paths.nnUNet_raw = os.environ.get("nnUNet_raw")
    nnunet_paths.nnUNet_preprocessed = os.environ.get("nnUNet_preprocessed")
    nnunet_paths.nnUNet_results = os.environ.get("nnUNet_results")

    dataset_name_id_conversion = importlib.import_module("nnunetv2.utilities.dataset_name_id_conversion")
    dataset_name_id_conversion.nnUNet_raw = nnunet_paths.nnUNet_raw
    dataset_name_id_conversion.nnUNet_preprocessed = nnunet_paths.nnUNet_preprocessed
    dataset_name_id_conversion.nnUNet_results = nnunet_paths.nnUNet_results

    file_path_utilities = importlib.import_module("nnunetv2.utilities.file_path_utilities")
    runner_module = importlib.import_module("monai.apps.nnunet.nnunetv2_runner")
    training_module = importlib.import_module("nnunetv2.run.run_training")
    predictor_module = importlib.import_module("nnunetv2.inference.predict_from_raw_data")
    return {
        "nnUNetV2Runner": runner_module.nnUNetV2Runner,
        "run_training": training_module.run_training,
        "nnUNetTrainerBase": training_module.nnUNetTrainer,
        "maybe_load_checkpoint": training_module.maybe_load_checkpoint,
        "nnUNetPredictor": predictor_module.nnUNetPredictor,
        "maybe_convert_to_dataset_name": dataset_name_id_conversion.maybe_convert_to_dataset_name,
        "get_output_folder": file_path_utilities.get_output_folder,
    }


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_name)


def build_runner(config: dict[str, Any], work_dir: Path, trainer_class_name: str):
    apply_nnunet_env(config)
    components = import_nnunet_components()
    work_dir.mkdir(parents=True, exist_ok=True)
    return components["nnUNetV2Runner"](
        input_config=copy.deepcopy(config),
        trainer_class_name=trainer_class_name,
        work_dir=str(work_dir),
    )


def prepare_dataset(runner: nnUNetV2Runner, args: argparse.Namespace) -> None:
    runner.convert_dataset()
    runner.plan_and_process(
        c=tuple(args.configs),
        n_proc=tuple(args.n_proc for _ in args.configs),
        verify_dataset_integrity=False,
        gpu_memory_target=args.gpu_memory_target,
    )


def get_dataset_name(config: dict[str, Any]) -> str:
    apply_nnunet_env(config)
    components = import_nnunet_components()
    return components["maybe_convert_to_dataset_name"](str(config["dataset_name_or_id"]))


def strip_nii_suffix(path_str: str) -> str:
    name = Path(path_str).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return Path(path_str).stem


def load_requested_split(split_json_path: Path) -> dict[str, list[str]]:
    payload = json.loads(split_json_path.read_text(encoding="utf-8"))
    # 同时兼容 {"train": ..., "val": ...} 和 {"fold_0": {...}} 两种写法，便于复用外部生成的 split。
    if isinstance(payload, dict) and "train" in payload and "val" in payload:
        train = payload["train"]
        val = payload["val"]
    elif isinstance(payload, dict) and "fold_0" in payload:
        fold = payload["fold_0"]
        train = fold.get("train")
        val = fold.get("val")
    else:
        raise ValueError(f"split_json 格式不支持: {split_json_path}")

    if not isinstance(train, list) or not all(isinstance(item, str) for item in train):
        raise ValueError(f"split_json.train 必须是字符串列表: {split_json_path}")
    if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
        raise ValueError(f"split_json.val 必须是字符串列表: {split_json_path}")
    if not train or not val:
        raise ValueError(f"split_json 的 train/val 不能为空: {split_json_path}")
    return {"train": train, "val": val}


def ensure_split_file(config: dict[str, Any], dataset_name: str) -> Path:
    preprocessed_root = Path(str(config["nnunet_preprocessed"])) / dataset_name
    raw_root = Path(str(config["nnunet_raw"])) / dataset_name
    split_path = preprocessed_root / "splits_final.json"
    if split_path.exists():
        return split_path

    datalist_path = raw_root / "datalist.json"
    if not datalist_path.exists():
        raise FileNotFoundError(f"找不到 nnU-Net 预处理后的 datalist: {datalist_path}")

    datalist = json.loads(datalist_path.read_text(encoding="utf-8"))
    training_entries = [entry for entry in datalist.get("training", []) if "new_name" in entry]
    train_names = [entry["new_name"] for entry in training_entries]
    if not train_names:
        raise ValueError(f"nnU-Net 训练集为空，无法生成 split: {datalist_path}")

    if "split_json" in config:
        split_request = load_requested_split(Path(str(config["split_json"])))
        # split_json 里记录的是原始 case 名，nnU-Net 训练时实际使用 new_name，需要在这里做一次映射。
        image_to_new_name = {strip_nii_suffix(entry["image"]): entry["new_name"] for entry in training_entries}
        missing_train = [name for name in split_request["train"] if name not in image_to_new_name]
        missing_val = [name for name in split_request["val"] if name not in image_to_new_name]
        if missing_train or missing_val:
            raise ValueError(
                "split_json 中存在未出现在 nnU-Net training datalist 的样本: "
                f"train_missing={missing_train} val_missing={missing_val}"
            )
        split = [
            {
                "train": [image_to_new_name[name] for name in split_request["train"]],
                "val": [image_to_new_name[name] for name in split_request["val"]],
            }
        ]
    elif len(train_names) == 1:
        # 演示数据可能只有一个样本；此时让 train/val 指向同一例，至少保证流程能完整走通。
        split = [{"train": train_names, "val": train_names}]
    else:
        split = [{"train": train_names[:-1], "val": train_names[-1:]}]

    preprocessed_root.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已创建自定义 nnU-Net split: {split_path}")
    return split_path


def train_model(config: dict[str, Any], args: argparse.Namespace, only_validation: bool = False) -> None:
    dataset_name = get_dataset_name(config)
    components = import_nnunet_components()
    device = resolve_device(args.device)
    ensure_split_file(config, dataset_name)
    print(f"nnU-Net 训练设备: {device}")
    if args.trainer_class_name == "nnUNetTrainer_1epoch":
        os.environ.setdefault("nnUNet_compile", "f")
        preprocessed_root = Path(str(config["nnunet_preprocessed"])) / dataset_name
        plans = json.loads((preprocessed_root / "nnUNetPlans.json").read_text(encoding="utf-8"))
        plans["continue_training"] = False
        dataset_json = json.loads((preprocessed_root / "dataset.json").read_text(encoding="utf-8"))
        base_cls = components["nnUNetTrainerBase"]
        # 这里动态构造一个本地 trainer 子类，只改 epoch/iteration 数，不改 nnU-Net 原始训练器实现。
        trainer_cls = type(args.trainer_class_name, (base_cls,), {})
        fold = int(args.fold) if str(args.fold) != "all" else args.fold
        for configuration in args.configs:
            trainer = trainer_cls(
                plans=plans,
                configuration=configuration,
                fold=fold,
                dataset_json=dataset_json,
                device=device,
            )
            trainer.num_epochs = 1
            # 演示模式压缩每个 epoch 的 iteration 数，控制运行时间，同时保留一次完整 train/val 路径。
            trainer.num_iterations_per_epoch = min(args.demo_train_iters, trainer.num_iterations_per_epoch)
            trainer.num_val_iterations_per_epoch = min(args.demo_val_iters, trainer.num_val_iterations_per_epoch)
            if torch.cuda.is_available():
                torch.backends.cudnn.deterministic = False
                torch.backends.cudnn.benchmark = True
            if only_validation:
                trainer.perform_actual_validation(False)
            else:
                trainer.run_training()
        return
    for configuration in args.configs:
        components["run_training"](
            dataset_name_or_id=dataset_name,
            configuration=configuration,
            fold=args.fold,
            trainer_class_name=args.trainer_class_name,
            plans_identifier="nnUNetPlans",
            export_validation_probabilities=False,
            continue_training=False,
            only_run_validation=only_validation,
            disable_checkpointing=False,
            val_with_best=False,
            device=device,
        )


def find_raw_dataset_folder(config: dict[str, Any]) -> Path:
    dataset_name = get_dataset_name(config)
    raw_root = Path(str(config["nnunet_raw"]))
    matches = sorted(raw_root.glob(f"{dataset_name}*"))
    if not matches:
        raise FileNotFoundError(f"在 {raw_root} 下找不到 {dataset_name} 对应的 raw 数据目录。")
    return matches[0]


def predict_model(config: dict[str, Any], args: argparse.Namespace) -> None:
    dataset_name = get_dataset_name(config)
    components = import_nnunet_components()
    raw_folder = find_raw_dataset_folder(config)
    source = args.predict_source or (raw_folder / "imagesTs")
    if not source.exists():
        raise FileNotFoundError(f"推理输入目录不存在: {source}")
    device = resolve_device(args.device)
    print(f"nnU-Net 推理设备: {device}")

    for configuration in args.configs:
        model_folder = Path(
            components["get_output_folder"](
                dataset_name_or_id=dataset_name,
                trainer_name=args.trainer_class_name,
                plans_identifier="nnUNetPlans",
                configuration=configuration,
            )
        )
        if not model_folder.exists():
            raise FileNotFoundError(f"模型目录不存在，请先完成训练: {model_folder}")

        output_dir = args.predict_output_dir or (args.work_dir / "predictions" / configuration)
        output_dir.mkdir(parents=True, exist_ok=True)
        predictor = components["nnUNetPredictor"](
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=device.type == "cuda",
            device=device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=True,
        )
        predictor.initialize_from_trained_model_folder(
            model_training_output_dir=str(model_folder),
            use_folds=(args.fold,),
            checkpoint_name=args.checkpoint_name,
        )
        predictor.predict_from_files(
            list_of_lists_or_source_folder=str(source),
            output_folder_or_list_of_truncated_output_files=str(output_dir),
            save_probabilities=False,
            overwrite=True,
            num_processes_preprocessing=1,
            num_processes_segmentation_export=1,
        )
        print(f"nnU-Net 推理输出: {output_dir}")


def resolve_prediction_image(source_dir: Path, prediction_path: Path) -> Path:
    stem = strip_nii_suffix(prediction_path.name)
    candidates = [
        source_dir / f"{stem}_0000.nii.gz",
        source_dir / f"{stem}.nii.gz",
        *sorted(source_dir.glob(f"{stem}_*.nii.gz")),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"无法为预测结果 {prediction_path.name} 找到对应原图，搜索目录: {source_dir}")


def build_visualization_root(args: argparse.Namespace, configuration: str, prediction_dir: Path) -> Path:
    if args.visualization_output_dir is None:
        return prediction_dir / "visualizations"
    if len(args.configs) == 1:
        return args.visualization_output_dir
    return args.visualization_output_dir / configuration


def visualize_predictions(config: dict[str, Any], args: argparse.Namespace) -> None:
    raw_folder = find_raw_dataset_folder(config)
    source_dir = args.predict_source or (raw_folder / "imagesTs")
    if not source_dir.exists():
        raise FileNotFoundError(f"预览所需原图目录不存在: {source_dir}")

    label_names = load_label_names(Path(str(config["datalist"])))

    for configuration in args.configs:
        prediction_dir = args.predict_output_dir or (args.work_dir / "predictions" / configuration)
        if not prediction_dir.exists():
            raise FileNotFoundError(f"推理输出目录不存在: {prediction_dir}")
        prediction_files = sorted(prediction_dir.glob("*.nii.gz"))
        if not prediction_files:
            raise FileNotFoundError(f"推理输出目录中没有 NIfTI 结果: {prediction_dir}")

        visualization_root = build_visualization_root(args, configuration, prediction_dir)
        visualization_root.mkdir(parents=True, exist_ok=True)
        manifests: list[dict[str, Any]] = []

        for prediction_path in prediction_files:
            image_path = resolve_prediction_image(source_dir, prediction_path)
            case_output_dir = visualization_root / strip_nii_suffix(prediction_path.name)
            manifest = build_prediction_preview(
                image_path=image_path,
                label_path=prediction_path,
                output_dir=case_output_dir,
                label_names=label_names,
                max_slices_per_axis=args.preview_slices_per_axis,
            )
            manifests.append(manifest)

        summary = {
            "prediction_dir": str(prediction_dir),
            "visualization_dir": str(visualization_root),
            "cases": manifests,
        }
        (visualization_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"nnU-Net 可视化输出: {visualization_root}")


def main() -> None:
    args = parse_args()
    config = resolve_config_paths(load_config(args.input_config), args.input_config)
    validate_config(config)
    print(f"nnU-Net 配置校验通过: {args.input_config}")

    if args.check_only:
        print("仅校验模式，未执行 nnU-Net 工作流。")
        return

    runner = build_runner(config, args.work_dir, args.trainer_class_name)

    if args.mode == "run":
        prepare_dataset(runner, args)
        train_model(config, args, only_validation=False)
        predict_model(config, args)
    elif args.mode == "prepare":
        prepare_dataset(runner, args)
    elif args.mode == "convert_dataset":
        runner.convert_dataset()
    elif args.mode == "plan_and_process":
        runner.plan_and_process(
            c=tuple(args.configs),
            n_proc=tuple(args.n_proc for _ in args.configs),
            verify_dataset_integrity=False,
            gpu_memory_target=args.gpu_memory_target,
        )
    elif args.mode == "train":
        train_model(config, args, only_validation=False)
    elif args.mode == "validate":
        train_model(config, args, only_validation=True)
    elif args.mode == "predict":
        predict_model(config, args)
        if args.save_visualizations:
            visualize_predictions(config, args)
    elif args.mode == "visualize":
        visualize_predictions(config, args)
    else:
        raise ValueError(f"不支持的 mode: {args.mode}")


if __name__ == "__main__":
    main()
