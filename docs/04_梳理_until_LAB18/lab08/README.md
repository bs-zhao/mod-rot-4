# Lab 08　第二波：E02 盲搜索

**结果**：E02 在 s9_2 上严格 10/12，9 次全过；粗略 12/12。

详细说明见[总结](../README.md)第 7 节；完整报告见 [08_wave4_2_second_wave/README.md](../../../metric_lab/08_wave4_2_second_wave/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_rotations.csv.gz`](all_rotations.csv.gz) | **全部旋转矩阵 R**，每行一个格子。用法：`U = R · Z`（s9_2 先把 Z 除以各轴标准差），Z 在 [`toy_models/subjects`](../toy_models/subjects)；其余对照方法和稳健性检验的旋转见 [原始实验的 npz](../../../metric_lab/08_wave4_2_second_wave/results) |
| [`all_results_by_model.csv.gz`](all_results_by_model.csv.gz) | **全部结果**：每个配置 × 模型 × 次数一行，含 MCC、最低对应相关 `MCC_min`、最大非对应相关 `leak`、余量 `margin` 和三档是否通过 |
| [`all_U_T_correlations.csv.gz`](all_U_T_correlations.csv.gz) | **全部 U–T 相关矩阵**（TEST 被试）。每行一个格子：真实参数 `parameter` 和对应到 `U_axis_matched_to` 的那条 U 轴的相关 |
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型。这里只有 E02 |
| [`blind_coverage.csv`](blind_coverage.csv) | 每个方法 × 坐标通过的模型数（严格）：所有种子都过、多数种子过 |
| [`blind_library_coverage.csv`](blind_library_coverage.csv) | 同上，两种坐标合并为 24 个库 |
| [`oracle_metric_practical.csv`](oracle_metric_practical.csv) | 真实函数的全局最优是否够好 |
| [`inference_estimator_comparison.csv`](inference_estimator_comparison.csv) | 改进推断方法的比较 |
| [`TU_heatmaps_E02.png`](TU_heatmaps_E02.png) | E02 找到的旋转的 U–T 热图 |

![E02 找到的旋转的 U–T 热图](TU_heatmaps_E02.png)
