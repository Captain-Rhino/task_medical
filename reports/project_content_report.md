# 项目内容报告

## 1. 项目概述

本项目围绕一批原始医学影像 `DICOM` 数据，完成了从数据可训练性审计、自动伪标注、到基于 `MONAI` 的分割模型训练与推理演示的完整闭环搭建。

本次工作的目标不是直接得到可部署的临床模型，而是验证以下问题：

1. 原始数据是否具备进入医学影像分割流程的基本条件。
2. 是否可以通过 `TotalSegmentator` 生成伪标签，替代缺失的人工标注完成演示训练。
3. 是否可以在当前环境下同时打通 `3D U-Net` 与 `nnU-Net` 两条训练推理链路。

## 2. 原始需求

需求可以拆成两部分：

1. 基于 `MONAI` 搭建 `nnU-Net` 与 `3D U-Net` 两种医学影像分割模型。
2. 检查 `data/` 下原始数据是否能够用于训练与输出演示，并在可行时跑通完整流程。

由于原始数据没有人工分割标注，最终采用的实现路径是：

`DICOM按序列拆分 -> TotalSegmentator自动伪标注 -> 转MONAI训练集 -> 3D U-Net训练与推理 -> nnU-Net训练与推理`

## 3. 数据审计结论

### 3.1 数据总体情况

- 原始病例目录数：`4`
- DICOM 文件数：`3195`
- 序列数：`68`
- 模态：全部为 `MR`
- 原始目录：[data](/mnt/d/keyan/task_yixue/data)
- 审计报告：
  - [reports/raw_data_audit.md](/mnt/d/keyan/task_yixue/reports/raw_data_audit.md)
  - [reports/raw_data_audit.json](/mnt/d/keyan/task_yixue/reports/raw_data_audit.json)

### 3.2 关键判断

审计后得到三个明确结论：

1. 这批数据可以重建出 `3D MR` 体数据。
2. 数据中没有任何人工监督标签，也没有 `DICOM SEG / RTSTRUCT / NIfTI mask`。
3. 数据内部混有 `ABDOMEN` 与 `PELVIS` 两类解剖区域，不能直接当作单一分割任务训练。

这意味着：

- 不能直接做标准监督训练。
- 必须引入预训练自动分割模型生成伪标签。
- 必须先按序列拆分，并选择适合自动分割的结构像序列。

### 3.3 全量 TotalSegmentator 审计补充

在后续工作中，又补跑了一次不筛标签、不挑序列的全量审计，用来回答“整批原始数据里，到底哪些序列能出标签、哪些标签真实出现过”。

全量审计结论：

- 全部 `68` 个 `MR` 序列都跑过 `TotalSegmentator total_mr --fast`
- `64` 个序列有非空标签
- `4` 个序列为空标签
- 全部出现过 `34` 类标签
- 空标签序列集中在 `PELVIS` 的 `b1000 / eADC` 派生图

对应报告：

- [reports/totalseg_full_label_audit_report.md](/mnt/d/keyan/task_yixue/reports/totalseg_full_label_audit_report.md)
- [outputs/totalseg_full_label_audit_fast/summary.md](/mnt/d/keyan/task_yixue/outputs/totalseg_full_label_audit_fast/summary.md)

## 4. 技术方案

### 4.1 总体方案

本项目最终采用以下技术路线：

1. 使用 `pydicom + SimpleITK` 对原始 `DICOM` 按 `SeriesInstanceUID` 重建为单序列 `NIfTI`。
2. 使用 `TotalSegmentator` 的 `total_mr` 任务生成 MR 多器官伪标签。
3. 将 `TotalSegmentator` 输出重映射为连续类别 ID，整理成 `MONAI decathlon` 风格数据集。
4. 以伪标签作为监督信号，分别训练：
   - `MONAI 3D U-Net`
   - `MONAI + nnUNetV2`
5. 输出训练结果、验证指标与推理示例。

### 4.2 关键实现文件

- 原始数据审计：[src/task_yixue/audit.py](/mnt/d/keyan/task_yixue/src/task_yixue/audit.py)
- 伪标签流水线：[src/task_yixue/pseudo_pipeline.py](/mnt/d/keyan/task_yixue/src/task_yixue/pseudo_pipeline.py)
- 3D U-Net 训练入口：[src/task_yixue/train_unet3d.py](/mnt/d/keyan/task_yixue/src/task_yixue/train_unet3d.py)
- nnU-Net 训练入口：[src/task_yixue/run_nnunet.py](/mnt/d/keyan/task_yixue/src/task_yixue/run_nnunet.py)
- 环境配置：[pyproject.toml](/mnt/d/keyan/task_yixue/pyproject.toml)
- 项目说明：[README.md](/mnt/d/keyan/task_yixue/README.md)

## 5. 实施过程

### 5.1 环境搭建

本项目使用 `uv` 管理 Python 环境，并安装了以下核心依赖：

- `torch 2.12.0+cu130`
- `monai 1.5.2`
- `nnunetv2 2.7.0`
- `TotalSegmentator 2.13.0`
- `pydicom`
- `SimpleITK`
- `nibabel`

另外，已验证当前运行环境 GPU 可用：

- GPU: `NVIDIA RTX A2000`
- CUDA: `13.0`
- PyTorch `torch.cuda.is_available() = True`

### 5.2 训练演示的序列筛选策略

这里的筛选只服务于后面的 `MONAI 3D U-Net / nnU-Net` 训练演示，不代表这些序列在全量审计中全部无效。

之所以在训练演示里降低 `DWI / ADC / scout / loc` 的优先级，是因为这类序列通常存在下面几类问题：

- 以扩散或派生对比为主，器官边界信息弱于常规结构像
- 视野、层厚和空间几何不稳定，容易出现缺片或非均匀采样
- 更容易得到空标签或不稳定伪标签

因此，流水线对每个病例做了筛选：

- 仅保留可重建 3D 的序列
- 优先结构像，如 `T1 / T2 / WATER / InPhase / 3D`
- 降低 `FAT / DWI / ADC / scout` 的优先级

最终用于演示的 3 个病例序列为：

1. `2026042814001982 / t2_fse_sag / ABDOMEN`
2. `2026050814051915 / WATER: 3D Ax LAVA FLEX / ABDOMEN`
3. `2026051914125196 / WATER: BH Ax LAVA FLEX / ABDOMEN`

### 5.3 伪标签策略调整

最初尝试的标签集合是 `liver / spleen / kidney_right / kidney_left`。  
这一路径失败，原因不是模型不可用，而是这 3 个演示序列对应视野内，这些器官基本没有稳定被分到，导致：

- `TotalSegmentator` 伪标签全空
- `nnU-Net` 在前景统计阶段报错

之后改为当前三例都能稳定产生的标签：

- `small_bowel`
- `colon`
- `urinary_bladder`

改完后整条链路可以顺利跑通。

## 6. 当前已完成的内容

### 6.1 伪标签数据集已生成

工作目录：

- [outputs/pseudo_pipeline_gpu_viscera](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera)

关键文件：

- 流水线报告：[outputs/pseudo_pipeline_gpu_viscera/pipeline_report.md](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/pipeline_report.md)
- 病例元数据：[outputs/pseudo_pipeline_gpu_viscera/cases.json](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/cases.json)
- MONAI 数据集：[outputs/pseudo_pipeline_gpu_viscera/monai_dataset/dataset.json](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/monai_dataset/dataset.json)
- nnU-Net 配置：[outputs/pseudo_pipeline_gpu_viscera/configs/nnunet_input.yaml](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/configs/nnunet_input.yaml)

### 6.2 3D U-Net 已训练完成

输出目录：

- [outputs/pseudo_pipeline_gpu_viscera/unet3d_run](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/unet3d_run)

关键产物：

- 模型权重：[best_metric_model.pt](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/unet3d_run/best_metric_model.pt)
- 推理叠加图：[prediction_overlay_center_slice.png](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/unet3d_run/demo/prediction_overlay_center_slice.png)

### 6.3 nnU-Net 已训练并完成测试推理

输出目录：

- 训练结果：
  [outputs/pseudo_pipeline_gpu_viscera/nnunet/nnUNet_results/Dataset701_monai_dataset/nnUNetTrainer_1epoch__nnUNetPlans__3d_fullres](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/nnunet/nnUNet_results/Dataset701_monai_dataset/nnUNetTrainer_1epoch__nnUNetPlans__3d_fullres)
- 推理输出：
  [outputs/pseudo_pipeline_gpu_viscera/nnunet_run/predictions/3d_fullres](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/nnunet_run/predictions/3d_fullres)

关键产物：

- `checkpoint_final.pth`
- `checkpoint_best.pth`
- 验证摘要：[summary.json](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/nnunet/nnUNet_results/Dataset701_monai_dataset/nnUNetTrainer_1epoch__nnUNetPlans__3d_fullres/fold_0/validation/summary.json)
- 测试推理结果：[case_2.nii.gz](/mnt/d/keyan/task_yixue/outputs/pseudo_pipeline_gpu_viscera/nnunet_run/predictions/3d_fullres/case_2.nii.gz)

## 7. 实验结果

### 7.1 伪标签统计

- `case_001`
  - `small_bowel = 6907`
  - `colon = 46890`
  - `urinary_bladder = 58623`
- `case_002`
  - `small_bowel = 18169`
  - `colon = 326272`
  - `urinary_bladder = 142880`
- `case_003`
  - `small_bowel = 67752`
  - `colon = 53777`
  - `urinary_bladder = 53486`

### 7.2 3D U-Net 结果

- 训练轮数：`1`
- 验证 Dice：`0.0096`

### 7.3 nnU-Net 结果

- 训练配置：`nnUNetTrainer_1epoch + 3d_fullres`
- 自定义 split：`1 train + 1 val`
- 前景平均 Dice：`0.0449`

类别级 Dice：

- `small_bowel = 0.0000`
- `colon = 0.0666`
- `urinary_bladder = 0.0682`

## 8. 关键问题与解决过程

### 8.1 原始数据无标签

问题：

- 原始 `DICOM` 数据没有人工标注，无法直接做监督训练。

处理：

- 引入 `TotalSegmentator` 生成伪标签。

### 8.2 目标器官与视野不匹配

问题：

- 初始选的 `liver / spleen / kidney` 在当前演示序列中基本为空。

处理：

- 改为 `small_bowel / colon / urinary_bladder`。

### 8.3 nnU-Net 5 折交叉验证不适用于当前极小样本

问题：

- 默认 `5-fold CV` 在 `2` 个训练样本上会失败。

处理：

- 自动生成 `splits_final.json`
- 将当前演示改为 `1 train + 1 val`

### 8.4 nnU-Net 环境变量读取时机

问题：

- `nnunetv2` 在模块导入时就读取 `nnUNet_raw / nnUNet_preprocessed / nnUNet_results`。

处理：

- 调整 `run_nnunet.py`，先设置环境，再导入相关组件，并显式同步模块级路径变量。

## 9. 当前结论

本项目已经证明：

1. 当前原始数据虽然没有人工标注，但可以通过 `TotalSegmentator` 生成伪标签，构造演示训练集。
2. `MONAI 3D U-Net` 与 `MONAI + nnU-Net` 两条训练链路都已经打通。
3. 当前 GPU 环境可正常用于 `TotalSegmentator`、`3D U-Net` 与 `nnU-Net` 的训练推理。

但也必须明确：

- 当前结果仅证明“工程闭环可运行”
- 不代表“模型已经有可用分割精度”
- 不代表“伪标签已经足够替代人工标注”

## 10. 剩余风险

1. 当前训练完全依赖伪标签，没有人工真值，误差会被教师模型带入学生模型。
2. 当前样本量极少，指标没有统计意义。
3. 原始数据内部仍混有腹部与盆腔任务，尚未形成更严格的单任务数据集。
4. `TotalSegmentator` 全精度 MR 器官模型权重下载存在网络波动，演示中主要使用了 `fast` 模式。

## 11. 潜在技术债

1. 当前伪标签质量没有引入人工校正流程。
2. `pseudo_pipeline.py` 仍偏演示型，后续可拆成更清晰的模块化命令。
3. `nnU-Net` 当前为适配小样本演示加入了最小 split 逻辑，后续真实项目需要换回正式交叉验证或独立验证集。
4. 当前没有形成标准实验管理层，例如多次实验配置对比、自动指标汇总与可视化对账。

## 12. 后续建议

建议按下面的顺序推进：

1. 固定单一任务和单一解剖区域，例如只做腹部腔道器官，或只做盆腔结构。
2. 先扩充病例数，再重新生成伪标签。
3. 抽取一小部分数据做人为校正，形成最小真值验证集。
4. 在真值验证集上比较：
   - `TotalSegmentator` 直接推理
   - `3D U-Net` 学生模型
   - `nnU-Net` 学生模型
5. 根据真值指标决定是否继续扩大伪标签训练规模。
