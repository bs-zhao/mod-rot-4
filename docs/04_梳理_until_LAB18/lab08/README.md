# Lab 08　第二波：E02 盲搜索

**结果**：E02 在 s9_2 上严格 10/12，9 次全过；粗略 12/12。

详细说明见[总结](../README.md)第 7 节；完整报告见 [08_wave4_2_second_wave/README.md](../../../metric_lab/08_wave4_2_second_wave/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型。这里只有 E02 |
| [`blind_coverage.csv`](blind_coverage.csv) | 每个方法 × 坐标通过的模型数（严格）：所有种子都过、多数种子过 |
| [`blind_library_coverage.csv`](blind_library_coverage.csv) | 同上，两种坐标合并为 24 个库 |
| [`oracle_metric_practical.csv`](oracle_metric_practical.csv) | 真实函数的全局最优是否够好 |
| [`inference_estimator_comparison.csv`](inference_estimator_comparison.csv) | 改进推断方法的比较 |
| [`TU_heatmaps_E02.png`](TU_heatmaps_E02.png) | E02 找到的旋转的 U–T 热图 |

![E02 找到的旋转的 U–T 热图](TU_heatmaps_E02.png)
