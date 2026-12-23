# Lab 14　不用 Decoder 的直接旋转（最终方法）

**结果**：粗略每次 26–28/30，7 次全过 26；较高 22；严格 16–17。

详细说明见[总结](../README.md)第 7 节；完整报告见 [14_direct_matrix_rotation/README_RESULTS.md](../../../metric_lab/14_direct_matrix_rotation/README_RESULTS.md)、[14_direct_matrix_rotation/README.md](../../../metric_lab/14_direct_matrix_rotation/README.md)。

| 文件 | 内容 |
|---|---|
| [`final_method_rotations.csv`](final_method_rotations.csv) | **最终方法的旋转矩阵**：30 个模型 × 7 批被试，每行一个格子 |
| [`final_method_U_T_correlations.csv`](final_method_U_T_correlations.csv) | **最终方法的全部 U–T 相关**，30 个模型 × 7 批被试 |
| [`final_method_all_runs.csv`](final_method_all_runs.csv) | 最终方法和 3 个对照，30 个模型 × 7 批被试的每次成绩。`MCC_min` 最低对应相关，`leak` 最大非对应相关，`practical` 即较高标准。名字含 ZI 的是测试过但不采用的版本 |
| [`random_and_supervised_baseline.csv`](random_and_supervised_baseline.csv) | 每个模型：随机旋转通过粗略（`random_rough`）和较高（`random`）标准的概率，监督旋转的成绩 |
| [`random_rotation_strict.csv`](random_rotation_strict.csv) | 随机旋转通过严格标准的概率 |
| [`resampling_strict_coverage.csv`](resampling_strict_coverage.csv) | 7 批被试的严格成绩。keep0、keep1 是互不重叠的两半，drop0–4 各留出 20% |
| [`resampling_strict_by_model.csv`](resampling_strict_by_model.csv) | 每个模型 7 次中严格通过几次 |
| [`best_configs_by_wave.csv`](best_configs_by_wave.csv) | 每个波次最好的 10 个配置（严格），含和不含 Z 分布信息分开列 |
| [`recovered_correlations.png`](recovered_correlations.png) | 最终方法在 30 个模型上的相关矩阵 |

![最终方法在 30 个模型上的相关矩阵](recovered_correlations.png)
