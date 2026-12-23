# Lab 18　只在真实观测点上求导

**结果**：粗略 27/30，三次全过；较高 20–21；严格 16–17。

详细说明见[总结](../README.md)第 7 节；完整报告见 [18_paired_observation_hessian/README_RESULTS.md](../../../metric_lab/18_paired_observation_hessian/README_RESULTS.md)、[18_paired_observation_hessian/README.md](../../../metric_lab/18_paired_observation_hessian/README.md)。

| 文件 | 内容 |
|---|---|
| [`first_round_all_results_by_model.csv.gz`](first_round_all_results_by_model.csv.gz) | 第一轮的全部结果：每个配置 × 模型一行 |
| [`confirmed_rotations.csv.gz`](confirmed_rotations.csv.gz) | 三次确认的全部旋转矩阵 |
| [`confirmed_U_T_correlations.csv.gz`](confirmed_U_T_correlations.csv.gz) | 三次确认的全部 U–T 相关 |
| [`confirmation_by_model.csv`](confirmation_by_model.csv) | 每个模型 × 种子 × 配置的成绩。`measure`：paired 真实配对，cartesian 重新交叉组合；`practical` 即较高标准 |
| [`seed_robustness.csv`](seed_robustness.csv) | 三个种子的较高、严格成绩及共同通过数 |
| [`lab17_18_rough_and_higher.csv`](lab17_18_rough_and_higher.csv) | Lab 17、18 全部配置的粗略和较高成绩 |
| [`first_round_all_configs.csv`](first_round_all_configs.csv) | 第一轮所有配置 |
| [`subject_overlap.csv`](subject_overlap.csv) | 三组被试的重叠情况 |
| [`paired_UT_panel.png`](paired_UT_panel.png) | 30 个模型的 U–T 热图 |

![30 个模型的 U–T 热图](paired_UT_panel.png)
