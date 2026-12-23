# Lab 10　第四波：重复、锁定、新网络确认

**结果**：经典模型 11/12；24 个新网络中 21 个通过（严格）。

详细说明见[总结](../README.md)第 7 节；完整报告见 [10_wave4_2_fourth_wave/README.md](../../../metric_lab/10_wave4_2_fourth_wave/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_rotations.csv.gz`](all_rotations.csv.gz) | **全部旋转矩阵 R**，每行一个格子。用法：`U = R · Z`（s9_2 先把 Z 除以各轴标准差），Z 在 [`toy_models/subjects`](../toy_models/subjects)；其余对照方法和稳健性检验的旋转见 [原始实验的 npz](../../../metric_lab/10_wave4_2_fourth_wave/results) |
| [`new_networks_rotations.csv.gz`](new_networks_rotations.csv.gz) | 24 个新网络上盲搜索找到的全部旋转矩阵，和 `new_networks_T_and_Z_by_subject.csv.gz` 里的 Z 配套使用（s9_2 先除以各轴标准差）。`batch`：CONF-A 是锁定的算法，CONF-A-CTRL 是对照，CONF-A-D 是换一组取点样本重新搜索的检查 |
| [`new_networks_U_T_correlations.csv.gz`](new_networks_U_T_correlations.csv.gz) | 这些旋转的 U–T 相关 |
| [`new_networks_T_and_Z_by_subject.csv.gz`](new_networks_T_and_Z_by_subject.csv.gz) | 24 个新网络的全部 8000 个被试：真实 T 和网络的 Z |
| [`all_results_by_model.csv.gz`](all_results_by_model.csv.gz) | **全部结果**：每个配置 × 模型 × 次数一行，含 MCC、最低对应相关 `MCC_min`、最大非对应相关 `leak`、余量 `margin` 和三档是否通过 |
| [`all_U_T_correlations.csv.gz`](all_U_T_correlations.csv.gz) | **全部 U–T 相关矩阵**（TEST 被试）。每行一个格子：真实参数 `parameter` 和对应到 `U_axis_matched_to` 的那条 U 轴的相关 |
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
