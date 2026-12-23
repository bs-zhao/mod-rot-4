# Lab 09　第三波：RW-GL

**结果**：RW-GL 在 s9 上严格 11/12，只有 CR4 失败。

详细说明见[总结](../README.md)第 7 节；完整报告见 [09_wave4_2_third_wave/README.md](../../../metric_lab/09_wave4_2_third_wave/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_results_by_model.csv.gz`](all_results_by_model.csv.gz) | **全部结果**：每个配置 × 模型 × 次数一行，含 MCC、最低对应相关 `MCC_min`、最大非对应相关 `leak`、余量 `margin` 和三档是否通过 |
| [`all_U_T_correlations.csv.gz`](all_U_T_correlations.csv.gz) | **全部 U–T 相关矩阵**（TEST 被试）。每行一个格子：真实参数 `parameter` 和对应到 `U_axis_matched_to` 的那条 U 轴的相关 |
| [`all_rotations.csv.gz`](all_rotations.csv.gz) | **全部旋转矩阵 R**，每行一个格子。用法：`U = R · Z`（s9_2 先把 Z 除以各轴标准差），Z 在 [`toy_models/subjects`](../toy_models/subjects) |
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型 |
| [`finalist_coverage.csv`](finalist_coverage.csv) | 最终候选 3×3 种子的成绩和失败的模型（严格） |
| [`coverage.csv`](coverage.csv) | 全部候选的成绩 |
| [`oracle_summary.csv`](oracle_summary.csv) | 在真实函数上全局搜索的结果 |
| [`final_selection.csv`](final_selection.csv) | 最终规则的选择顺序 |
| [`algorithm_lock.json`](algorithm_lock.json) | 写死的算法 |
| [`blind_heatmaps.png`](blind_heatmaps.png) | 盲旋转的 U–T 热图 |

![盲旋转的 U–T 热图](blind_heatmaps.png)
