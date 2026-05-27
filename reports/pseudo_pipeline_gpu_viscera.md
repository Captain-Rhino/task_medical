# TotalSegmentator 伪标签流水线演示结果

## 配置

- 数据来源：`data/`
- 选中病例数：`3`
- 选中标签：`small_bowel`、`colon`、`urinary_bladder`
- TotalSegmentator：`total_mr --fast`
- 3D U-Net：`1 epoch`
- nnU-Net：`nnUNetTrainer_1epoch + 3d_fullres + fold 0`

## 选中序列

- `case_001`：`2026042814001982 / t2_fse_sag / ABDOMEN / 21 slices`
- `case_002`：`2026050814051915 / WATER: 3D Ax LAVA FLEX / ABDOMEN / 100 slices`
- `case_003`：`2026051914125196 / WATER: BH Ax LAVA FLEX / ABDOMEN / 100 slices`

## 伪标签体素统计

- `case_001`：`small_bowel=6907` `colon=46890` `urinary_bladder=58623`
- `case_002`：`small_bowel=18169` `colon=326272` `urinary_bladder=142880`
- `case_003`：`small_bowel=67752` `colon=53777` `urinary_bladder=53486`

## 训练与推理产物

- MONAI 数据集：[outputs/pseudo_pipeline_gpu_viscera/monai_dataset/dataset.json](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/monai_dataset/dataset.json)
- 3D U-Net 最佳模型：[outputs/pseudo_pipeline_gpu_viscera/unet3d_run/best_metric_model.pt](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/unet3d_run/best_metric_model.pt)
- 3D U-Net 演示叠加图：[outputs/pseudo_pipeline_gpu_viscera/unet3d_run/demo/prediction_overlay_center_slice.png](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/unet3d_run/demo/prediction_overlay_center_slice.png)
- nnU-Net 验证结果：[outputs/pseudo_pipeline_gpu_viscera/nnunet/nnUNet_results/Dataset701_monai_dataset/nnUNetTrainer_1epoch__nnUNetPlans__3d_fullres/fold_0/validation/summary.json](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/nnunet/nnUNet_results/Dataset701_monai_dataset/nnUNetTrainer_1epoch__nnUNetPlans__3d_fullres/fold_0/validation/summary.json)
- nnU-Net 测试推理输出：[outputs/pseudo_pipeline_gpu_viscera/nnunet_run/predictions/3d_fullres/case_2.nii.gz](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/nnunet_run/predictions/3d_fullres/case_2.nii.gz)

## 指标

- 3D U-Net 验证 Dice：`0.0096`
- nnU-Net 单折验证前景平均 Dice：`0.0449`
- nnU-Net 单折验证类别 Dice：
  - `small_bowel`: `0.0000`
  - `colon`: `0.0666`
  - `urinary_bladder`: `0.0682`

## 说明

- 这是伪标签蒸馏演示，不是人工标注训练。
- 样本量只有 `3` 例，其中 `nnU-Net` 训练实际只用了 `1 train + 1 val` 的自定义 split。
- 指标仅说明流水线跑通，不能代表可部署精度。
