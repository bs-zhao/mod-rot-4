# Lab 17　坐标变形对指标的影响

**结果**：跨轴弯曲会破坏指标；修正度量后粗略 28/30，严格 15–16/30。

详细说明见[总结](../README.md)第 7 节；完整报告见 [17_coordinate_invariant/README_RESULTS.md](../../../metric_lab/17_coordinate_invariant/README_RESULTS.md)、[17_coordinate_invariant/README.md](../../../metric_lab/17_coordinate_invariant/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型。名字含 kurtosis、cumulant、joint 的使用了 Z 的分布，属于 ICA 类 |
| [`three_seed_strict_coverage.csv`](three_seed_strict_coverage.csv) | 三个种子的严格成绩、交集和并集 |
| [`which_distortion_breaks_metrics.csv`](which_distortion_breaks_metrics.csv) | 每种坐标变形下，8 个指标中出现更低分旋转的模型数（最少–最多） |
| [`eight_metrics_on_true_function.csv`](eight_metrics_on_true_function.csv) | 8 个指标在真实函数上的复现，都是 30/30 |
| [`metric_shape_distance.csv`](metric_shape_distance.csv) | 估计的度量和真实度量的距离 |
| [`oracle_transport.csv`](oracle_transport.csv) | 用真实坐标修正后的对照 |
| [`random_gate.csv`](random_gate.csv) | 随机旋转通过严格标准的比例 |
