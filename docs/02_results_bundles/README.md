# 结果汇总索引（截至 2026-12-22）

`outputs/` 不进入 git，所以结果包的 README 和一些预注册文件此前只在本地。本文件夹把它们复制到 GitHub，并列出项目全部结果的位置。

> **最终结论请先看 [项目总结](../03_final_summary/README.md)**：不使用 ICA 类信息的同一固定盲算法，按粗略标准（每个对应相关 > .55 且大于非对应）每次恢复 26–28/30（随机 19.3）；按较高标准 22/30（随机 4.6）。

## 0. 各实验的结论（严格标准）

**目标是用同一个固定盲算法在 30 个模型上全部恢复真实参数。按严格标准，没有任何方法达到，站得住的水平约 20/30；不用 ICA 类信息时为 16–17/30。**

| 实验 | 做法 | 结果（通过数 / 30） |
|---|---|---|
| Lab 13 | 用冻结 Decoder 的 Sobol 与差分指标 | 最好单次 18；换种子三次都过 15 |
| Lab 14 | 不用 Decoder，直接从数据求旋转 | 换训练被试 7 次为 20–21（含 Z 独立性）、16–17（只用响应） |
| Lab 15（Z 弯曲） | 找 Z 弯曲的来源，用小 β 和白化减少它 | 只做白化 20 → 20；10 个失败中 9 个由弯曲造成；小 β 能减小弯曲，但只调 β 不够 |
| Lab 15（DSC） | 数据支持的曲率估计 | 主要路线最好 7；对照（只看 Z 的峰度）10 |
| Lab 18-P | 真实配对观测的二阶量 | 严格标准三次都过 16；放宽的实用标准三次都过 20 |

- Lab 18-P 的"实用标准"（MCC ≥ .80，最大非对应相关 ≤ .40，margin > 0）比其他行宽，不能直接和 20/30 比较；用同一实用标准，Lab 14 只用响应的最终方法为 22。
- 多数"最好"是看过真值后从许多配置里挑的，偏乐观；换种子或换被试的数字更可信。
- 有两个互相独立的实验都叫 Lab 15，请按分支名区分。
- 主要障碍：Z 与真实参数的关系是弯的，而旋转是线性的，拉不直它。

## 1. 本文件夹内容

| 文件 | 内容 | 本地原件 |
|---|---|---|
| [08_wave4_2_second_wave_key.md](08_wave4_2_second_wave_key.md) | Wave 4-2 第二波结果包说明 | `outputs/metric_lab/08_wave4_2_second_wave_key/` |
| [09_wave4_2_third_wave_key.md](09_wave4_2_third_wave_key.md) | 第三波结果包说明（451 MB 文件夹，zip 413 MB） | `outputs/metric_lab/09_wave4_2_third_wave_key/`、`.zip` |
| [10_wave4_2_fourth_wave_key.md](10_wave4_2_fourth_wave_key.md) | 第四波结果包说明（385 MB 文件夹，zip 186 MB，含 24 个 CONF-A NP） | `outputs/metric_lab/10_wave4_2_fourth_wave_key/`、`.zip` |
| [11_a_series_w4_key.md](11_a_series_w4_key.md) | A 系列 W4 结果包说明 | `outputs/metric_lab/11_a_series_w4_key.zip` |
| [13_sobol_rotation_W6/](13_sobol_rotation_W6/) | Lab 13 W6B/W6C/W6D 的预注册假设（在计算前写下）和 W6D 第 3 步结果表 | `outputs/metric_lab/13_sobol_rotation/W6*/` |

结果包里的大文件（checkpoint、盲搜索 npz、日志）仍只在本地，没有上传。各 README 写明了哪些文件被省略，以及重新生成的命令。

## 2. 各实验室结果所在位置

**main 分支**（`metric_lab/<编号>/README.md`，汇总见 [metric_lab/README.md](../../metric_lab/README.md)）：

| 编号 | 实验室 | 说明 |
|---|---|---|
| 01–07 | Hessian 曲率能量、盲 NN 旋转、S9 曲线、热图、角度通过、Wave 1 筛选、统一基准 | 各自的 README |
| 08 | Wave 4-2 第二波 | `metric_lab/08_wave4_2_second_wave/README.md` |
| 09 | Wave 4-2 第三波 | 没有固定算法能恢复全部 12 个 toy；RW-GL 被锁定为开发阶段的选择 |
| 10 | Wave 4-2 第四波 | Q05 的 12/12 没有复现（复现结果 11/12，CR4 仍未解决）。在新数据上做 CONF-A 确认：锁定规则 21/24 个 NP 通过，W3 锁定 20/24，E02 13/24 |
| 11 | A 系列 W4 | `metric_lab/11_a_series_w4/README.md`；Stage A 见 [docs/00_project_flow/05_A_series_stage_a_README.md](../00_project_flow/05_A_series_stage_a_README.md) |
| 12 | 函数结构 | `metric_lab/12_functional_structure/` |
| 13 | Sobol 旋转 | `metric_lab/13_sobol_rotation/README_RESULTS.md`：W6D 完成，用数据校正 Decoder 没有提升（三种子都是 14 对 14），没有达到 T0。完整结果表在 [results/](../../metric_lab/13_sobol_rotation/results/README.md) |

**独立分支**（每个分支都已推送到 origin）：

| 分支 | 最后一次提交 | 状态 |
|---|---|---|
| [`lab14-direct-matrix`](https://github.com/bs-zhao/mod-rot-4/blob/lab14-direct-matrix/metric_lab/14_direct_matrix_rotation/README_RESULTS.md) | d8a67f1，2026-12-22 | 六波之后的阶段总结：稳健约 20/30，没有达到 T0；中心区域检验为阴性。各波次完整成绩表在 [results/](https://github.com/bs-zhao/mod-rot-4/blob/lab14-direct-matrix/metric_lab/14_direct_matrix_rotation/results/README.md) |
| [`lab15-z-bending`](https://github.com/bs-zhao/mod-rot-4/blob/lab15-z-bending/metric_lab/15_z_bending/README_RESULTS.md) | 1b5015d，2026-12-22 | 30 个现用 Z 只做白化：20/30，不变；诊断查明失败主要来自弯曲；其余重训为收束项目停止 |
| [`lab15-data-supported-curvature`](https://github.com/bs-zhao/mod-rot-4/blob/lab15-data-supported-curvature/metric_lab/15_data_supported_curvature/README_RESULTS.md) | 14d660e，2026-12-15 | 移交已验证的 Lab 15 结果和 SHA 锁定的旋转包 |
| [`lab16-orthogonal-recovery`](https://github.com/bs-zhao/mod-rot-4/blob/lab16-orthogonal-recovery/metric_lab/16_orthogonal_recovery/README_RESULTS.md) | c5129ed，2026-12-15 | 诊断：30 个模型都存在满足严格标准的正交旋转，失败不是因为正交旋转做不到 |
| [`lab17-coordinate-invariant`](https://github.com/bs-zhao/mod-rot-4/blob/lab17-coordinate-invariant/metric_lab/17_coordinate_invariant/README_RESULTS.md) | 4767322，2026-12-16 | 用梯度或 Fisher 度量修正冻结 Decoder 上的指标：严格标准 15–16/30，三种子交集 15；改善集中在低维模型 |
| [`lab18-paired-observation-hessian`](https://github.com/bs-zhao/mod-rot-4/blob/lab18-paired-observation-hessian/metric_lab/18_paired_observation_hessian/README_RESULTS.md) | de1692f，2026-12-16 | 发布 Lab 18-P 三种子确认结果和固定旋转 |

协议文档在 `docs/00_project_flow/`（`wave4-2/` 下有第 1–7 波 README 和总览）。
