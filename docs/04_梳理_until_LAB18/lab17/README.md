# Lab 17　坐标变形对指标的影响

**结果**：跨轴弯曲会破坏指标；修正度量后粗略 28/30，严格 15–16/30。

详细说明见[总结](../README.md)第 7 节；完整报告见 [17_coordinate_invariant/README_RESULTS.md](../../../metric_lab/17_coordinate_invariant/README_RESULTS.md)、[17_coordinate_invariant/README.md](../../../metric_lab/17_coordinate_invariant/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_results_by_model.csv.gz`](all_results_by_model.csv.gz) | **全部结果**：每个配置 × 模型 × 次数一行，含 MCC、最低对应相关 `MCC_min`、最大非对应相关 `leak`、余量 `margin` 和三档是否通过 |
| [`all_U_T_correlations.csv.gz`](all_U_T_correlations.csv.gz) | **全部 U–T 相关矩阵**（TEST 被试）。每行一个格子：真实参数 `parameter` 和对应到 `U_axis_matched_to` 的那条 U 轴的相关 |
| [`all_rotations.csv.gz`](all_rotations.csv.gz) | **全部旋转矩阵 R**，每行一个格子。用法：`U = R · Z`（s9_2 先把 Z 除以各轴标准差），Z 在 [`toy_models/subjects`](../toy_models/subjects) |
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型。名字含 kurtosis、cumulant、joint 的使用了 Z 的分布，属于 ICA 类 |
| [`three_seed_strict_coverage.csv`](three_seed_strict_coverage.csv) | 三个种子的严格成绩、交集和并集 |
| [`which_distortion_breaks_metrics.csv`](which_distortion_breaks_metrics.csv) | 每种坐标变形下，8 个指标中出现更低分旋转的模型数（最少–最多） |
| [`eight_metrics_on_true_function.csv`](eight_metrics_on_true_function.csv) | 8 个指标在真实函数上的复现，都是 30/30 |
| [`metric_shape_distance.csv`](metric_shape_distance.csv) | 估计的度量和真实度量的距离 |
| [`oracle_transport.csv`](oracle_transport.csv) | 用真实坐标修正后的对照 |
| [`random_gate.csv`](random_gate.csv) | 随机旋转通过严格标准的比例 |
