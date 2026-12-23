# Lab 10　第四波：重复、锁定、新网络确认

**结果**：经典模型 11/12；24 个新网络中 21 个通过（严格）。

详细说明见[总结](../README.md)第 7 节；完整报告见 [10_wave4_2_fourth_wave/README.md](../../../metric_lab/10_wave4_2_fourth_wave/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型 |
| [`coverage.csv`](coverage.csv) | 每一批重复中全部通过的模型数，和失败模型的次数 |
| [`confirmation_by_network.csv`](confirmation_by_network.csv) | 24 个新网络各自的成绩：`passed` / `runs`、MCC、非对应相关、监督上限 |
| [`confirmation_runs.csv`](confirmation_runs.csv) | 24 个新网络的数据种子、训练种子、R² 和监督上限 |
| [`deployment_readout_dev.csv`](deployment_readout_dev.csv) | 只取一个最终答案时是否通过 |
| [`gap2_summary.csv`](gap2_summary.csv) | 网络和真实函数的一致程度 |
| [`oracle_global.csv`](oracle_global.csv) | 真实函数上的全局搜索 |
| [`algorithm_lock_W4.json`](algorithm_lock_W4.json) | 写死的算法 W4-Q05-v1 |
| [`heatmaps_s9.png`](heatmaps_s9.png) | U–T 热图 |

![U–T 热图](heatmaps_s9.png)
