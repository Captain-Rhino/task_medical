# TotalSegmentator 全量全标签审计报告

## 1. 审计范围

这次审计不做标签筛选，也不做人为挑序列，直接对 [data](/mnt/d/keyan/task_yixue/data) 下全部 `4` 个病例、`68` 个 `MR` 序列执行：

`DICOM按序列拆分 -> TotalSegmentator total_mr --fast -> 全标签统计`

对应输出目录：

- [outputs/totalseg_full_label_audit_fast](/mnt/d/keyan/task_yixue/outputs/totalseg_full_label_audit_fast)

核心汇总文件：

- [summary.md](/mnt/d/keyan/task_yixue/outputs/totalseg_full_label_audit_fast/summary.md)
- [summary.json](/mnt/d/keyan/task_yixue/outputs/totalseg_full_label_audit_fast/summary.json)

## 2. 总体结果

- 序列总数：`68`
- 有标签序列数：`64`
- 空标签序列数：`4`
- 出现过的标签总数：`34`
- 未出现的标签总数：`16`

按病例统计：

- `2026042814001982`：`9 / 9` 个序列有标签
- `2026050214022930`：`12 / 13` 个序列有标签
- `2026050814051915`：`19 / 20` 个序列有标签
- `2026051914125196`：`24 / 26` 个序列有标签

## 3. 哪些标签真实出现过

出现频次最高的 10 个标签：

1. `colon`：`62`
2. `gluteus_maximus_right`：`62`
3. `hip_right`：`62`
4. `gluteus_maximus_left`：`61`
5. `hip_left`：`61`
6. `sacrum`：`61`
7. `iliopsoas_left`：`60`
8. `iliopsoas_right`：`59`
9. `femur_left`：`53`
10. `autochthon_left`：`48`

低频标签：

- `brain`：`1`
- `lung_left`：`1`
- `prostate`：`1`
- `aorta`：`2`
- `heart`：`2`
- `kidney_left`：`2`
- `liver`：`2`
- `lung_right`：`2`

完整 34 类标签清单见：

- [outputs/totalseg_full_label_audit_fast/summary.md](/mnt/d/keyan/task_yixue/outputs/totalseg_full_label_audit_fast/summary.md)

## 4. 哪些数据没有标签

空标签序列共 `4` 个，全部来自 `PELVIS` 的扩散派生序列：

1. `2026050214022930__epi_dwi_tra_b50_1000_b1000__24915_0570fe36`
   - 序列描述：`epi_dwi_tra_b50_1000_b1000`
   - `body_part_examined`：`PELVIS`
2. `2026050814051915__eADC__2_bd23dde1`
   - 序列描述：`eADC`
   - `body_part_examined`：`PELVIS`
3. `2026051914125196__eADC__2_f25e8dcb`
   - 序列描述：`eADC`
   - `body_part_examined`：`PELVIS`
4. `2026051914125196__eADC__2_57760380`
   - 序列描述：`eADC`
   - `body_part_examined`：`PELVIS`

## 5. 对训练可用性的判断

这批数据现在可以给出更客观的结论：

1. `TotalSegmentator total_mr --fast` 在这套原始数据上可以批量跑通。
2. 绝大多数序列都能得到非空伪标签，但标签类型以腹盆部结构为主。
3. 真正完全空结果的序列，集中在 `b1000 / eADC` 这类扩散派生图。
4. 这说明数据不是“不能分割”，而是“不同序列对器官自动分割的适配性差异很大”。

## 6. 风险

这份统计反映的是“预训练模型是否给出响应”，不是人工真值。

主要风险有两类：

1. 部分序列存在切片间距不均匀或缺片告警，伪标签可用性弱于常规结构像。
2. 少数低频标签可能是大视野或误分割带来的偶发响应，不能直接当作稳定训练目标。

因此，后续如果继续做 `MONAI 3D U-Net / nnU-Net` 训练，应该优先使用：

- 非空标签序列
- 结构像优先于派生扩散图
- 标签出现频次较高且解剖位置一致的器官
