# MONAI 医学影像分割脚手架

这个仓库现在包含三部分能力：

1. 原始 `DICOM` 数据审计：判断数据能否直接用于监督式 3D 分割训练。
2. `TotalSegmentator -> MONAI` 伪标签流水线：按序列拆分、自动分割、整理训练集。
3. MONAI 3D U-Net 训练入口：要求输入已经整理成带 `image/label` 的数据集。
4. MONAI `nnUNetV2Runner` 入口：要求输入已经整理成 `datalist + dataroot + modality`。

## 当前数据结论

`data/` 里的 4 个病例目录共包含 3195 个 `DICOM` 文件，全部是 `MR Image Storage`，没有任何 `DICOM SEG / RTSTRUCT / NIfTI mask / PNG mask` 之类的监督标签。  
因此：

- 可以作为原始影像来源使用。
- 可以重建出 3D MR 体数据。
- 不能直接用于 `nnU-Net` 或 `3D U-Net` 的监督分割训练与输出演示。

更具体的审计结果见：

- [reports/raw_data_audit.md](/mnt/d/keyan/task_yixue/reports/raw_data_audit.md)
- [reports/raw_data_audit.json](/mnt/d/keyan/task_yixue/reports/raw_data_audit.json)
- [reports/totalseg_full_label_audit_report.md](/mnt/d/keyan/task_yixue/reports/totalseg_full_label_audit_report.md)

数据预览图输出在：

- [outputs/previews](/mnt/d/keyan/task_yixue/outputs/previews)

## TotalSegmentator 全量全标签审计

不筛标签、不挑序列的全量审计：

`DICOM按序列拆分 -> TotalSegmentator(total_mr --fast)全标签推理 -> 统计标签存在性`

当前结果：

- 全部 `68` 个 MR 序列都已跑过
- `64` 个序列至少产出 1 个标签
- `4` 个序列标签全空
- 全部出现过 `34` 类标签
- 空标签序列全部来自 `PELVIS` 的派生序列：
  - `2026050214022930 / epi_dwi_tra_b50_1000_b1000`
  - `2026050814051915 / eADC`
  - `2026051914125196 / eADC`（2 个不同序列）

完整输出在：

- [outputs/totalseg_full_label_audit_fast/summary.md](/mnt/d/keyan/task_yixue/outputs/totalseg_full_label_audit_fast/summary.md)
- [outputs/totalseg_full_label_audit_fast/summary.json](/mnt/d/keyan/task_yixue/outputs/totalseg_full_label_audit_fast/summary.json)
- [reports/totalseg_full_label_audit_report.md](/mnt/d/keyan/task_yixue/reports/totalseg_full_label_audit_report.md)

## 已跑通的伪标签演示

已经基于当前数据跑通了一条最小闭环：

`DICOM序列拆分 -> TotalSegmentator(total_mr fast) -> 伪标签重映射 -> MONAI 3D U-Net -> nnU-Net`

当前成功使用的伪标签类别是：

- `small_bowel`
- `colon`
- `urinary_bladder`

完整输出在：

- [outputs/pseudo_pipeline_gpu_viscera/pipeline_report.md](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/pipeline_report.md)
- [outputs/pseudo_pipeline_gpu_viscera/cases.json](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/cases.json)
- [outputs/pseudo_pipeline_gpu_viscera/unet3d_run](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/unet3d_run)
- [outputs/pseudo_pipeline_gpu_viscera/nnunet_run/predictions/3d_fullres](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/nnunet_run/predictions/3d_fullres)
- `MONAI 3D U-Net` 预测预览图默认输出到 `unet3d_run/predictions/<section>/<case>/visualizations/`
- `nnU-Net` 推理预览图默认输出到 `predictions/<configuration>/visualizations/<case>/`

## 基于全量审计结果直接训练

如果不再人为挑标签，而是直接把全量审计后的非空序列转成新的训练集，可以使用：

```bash
.venv/bin/python -m task_yixue.full_audit_training \
  --audit-dir outputs/totalseg_full_label_audit_fast \
  --work-dir outputs/full_audit_training_run \
  --validation-study-id 2026042814001982 \
  --skip-existing
```

这条路径的特点是：

- 直接使用全量审计里 `64` 个非空序列
- 直接使用全局出现过的 `34` 类标签
- 按 `study` 级划分训练/验证，避免同一 study 的多序列同时进入训练和验证
- 输出 MONAI datalist、nnU-Net datalist、自定义 `split_fold0.json`、3D U-Net 结果和 nnU-Net 结果


## 环境

当前工程使用 `uv` 管理 Python 环境。


## 审计原始数据

```bash
.venv/bin/python -m task_yixue.audit \
  --data-dir data \
  --report-json reports/raw_data_audit.json \
  --report-md reports/raw_data_audit.md \
  --preview-dir outputs/previews
```

## 训练 3D U-Net

`train-monai-unet3d` 需要一个 decathlon 风格的数据清单，例如：

```json
{
  "training": [
    {
      "image": "imagesTr/case_001.nii.gz",
      "label": "labelsTr/case_001.nii.gz"
    }
  ],
  "validation": [
    {
      "image": "imagesTs/case_101.nii.gz",
      "label": "labelsTs/case_101.nii.gz"
    }
  ]
}
```

检查数据集是否满足训练入口：

```bash
.venv/bin/python -m task_yixue.train_unet3d \
  --dataset-root prepared/dataset \
  --dataset-json prepared/dataset/dataset.json \
  --check-only
```

启动训练：

```bash
.venv/bin/python -m task_yixue.train_unet3d \
  --dataset-root prepared/dataset \
  --dataset-json prepared/dataset/dataset.json \
  --output-dir outputs/unet3d_run
```

训练完成后，脚本会自动对 `validation` 集导出：

- 预测分割：`outputs/unet3d_run/predictions/validation/<case>/prediction.nii.gz`
- 三视图叠加图：`outputs/unet3d_run/predictions/validation/<case>/visualizations/orthogonal_views_overlay.png`
- 二维切片叠加图：`outputs/unet3d_run/predictions/validation/<case>/visualizations/slices/*.png`

如果只想对已经训练好的 `MONAI 3D U-Net` 模型单独导出预测和截图，可以执行：

```bash
.venv/bin/python -m task_yixue.train_unet3d \
  --mode predict \
  --dataset-root prepared/dataset \
  --dataset-json prepared/dataset/dataset.json \
  --predict-key validation \
  --output-dir outputs/unet3d_run \
  --out-channels 4 \
  --channels 8 16 32 64 \
  --strides 2 2 2 \
  --roi-size 64 64 64 \
  --spacing 1.5 1.5 1.5
```

说明：

- `predict` 模式会读取 `output-dir/best_metric_model.pt`
- 推理输出会保存在 `predictions/<section>/<case>/`
- 如果训练时改过 `channels / strides / out_channels / roi-size / spacing`，预测时需要保持一致

## 训练 nnU-Net

`run-monai-nnunet` 需要一个 MONAI `nnUNetV2Runner` 输入配置，例如 [configs/nnunet_input.example.yaml](/mnt/d/keyan/task_yixue/configs/nnunet_input.example.yaml)。

先做结构校验：

```bash
.venv/bin/python -m task_yixue.run_nnunet \
  --input-config configs/nnunet_input.example.yaml \
  --check-only
```

正式运行完整流程：

```bash
.venv/bin/python -m task_yixue.run_nnunet \
  --input-config configs/nnunet_input.example.yaml \
  --mode run
```

如果只想对已经生成的 `nnU-Net` 推理结果补三视图和二维切片预览，可以执行：

```bash
.venv/bin/python -m task_yixue.run_nnunet \
  --input-config configs/nnunet_input.example.yaml \
  --mode visualize
```

默认会输出：

- 三视图叠加图：`predictions/<configuration>/visualizations/<case>/orthogonal_views_overlay.png`
- 二维切片叠加图：`predictions/<configuration>/visualizations/<case>/slices/*.png`
- 可视化清单：`predictions/<configuration>/visualizations/summary.json`

## 运行伪标签流水线

先做全量全标签审计：

```bash
.venv/bin/python -m task_yixue.totalseg_full_audit \
  --data-dir data \
  --work-dir outputs/totalseg_full_label_audit_fast \
  --task total_mr \
  --fast \
  --device cuda \
  --weights-dir outputs/pseudo_pipeline_gpu_viscera/runtime/totalseg_weights \
  --skip-existing
```

再运行面向训练演示的伪标签流水线：

按序列拆分 `DICOM`，调用 `TotalSegmentator` 自动生成伪标签，并继续跑 `3D U-Net` 与 `nnU-Net` 演示：

```bash
.venv/bin/python -m task_yixue.pseudo_pipeline \
  --data-dir data \
  --work-dir outputs/pseudo_pipeline_gpu_viscera \
  --preferred-body-parts ABDOMEN \
  --roi-subset small_bowel colon urinary_bladder \
  --selected-labels small_bowel colon urinary_bladder \
  --max-studies 4 \
  --max-series-per-study 1 \
  --totalseg-device cuda \
  --totalseg-fast \
  --train-unet \
  --train-nnunet \
  --unet-epochs 1 \
  --nnunet-device cuda
```

说明：

- 全量审计和训练演示是两件事。全量审计不筛标签，用来回答“哪些序列有标签、哪些标签真实出现过”。
- 如果 `roi_subset` 结果全空，流水线会自动回退到同模型的全标签输出，再做标签重映射。
- 当前样本量极小，`nnU-Net` 默认 5 折会失败，所以脚本会自动生成最小 `splits_final.json`。
- 这套结果属于伪标签蒸馏演示，不代表真实人工标注精度。
