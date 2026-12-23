# Lab 09　第三波：RW-GL

**结果**：RW-GL 在 s9 上严格 11/12，只有 CR4 失败。

详细说明见[总结](../README.md)第 7 节；完整报告见 [09_wave4_2_third_wave/README.md](../../../metric_lab/09_wave4_2_third_wave/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型 |
| [`finalist_coverage.csv`](finalist_coverage.csv) | 最终候选 3×3 种子的成绩和失败的模型（严格） |
| [`coverage.csv`](coverage.csv) | 全部候选的成绩 |
| [`oracle_summary.csv`](oracle_summary.csv) | 在真实函数上全局搜索的结果 |
| [`final_selection.csv`](final_selection.csv) | 最终规则的选择顺序 |
| [`algorithm_lock.json`](algorithm_lock.json) | 写死的算法 |
| [`blind_heatmaps.png`](blind_heatmaps.png) | 盲旋转的 U–T 热图 |

![盲旋转的 U–T 热图](blind_heatmaps.png)
