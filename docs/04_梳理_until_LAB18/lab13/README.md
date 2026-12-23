# Lab 13　Sobol、交互系数、有限差分、校正 Decoder

**结果**：严格最好 16–18/30；关键诊断是 Z 的坐标弯曲。

详细说明见[总结](../README.md)第 7 节；完整报告见 [13_sobol_rotation/README_RESULTS.md](../../../metric_lab/13_sobol_rotation/README_RESULTS.md)、[13_sobol_rotation/README.md](../../../metric_lab/13_sobol_rotation/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_rotations.csv.gz`](all_rotations.csv.gz) | **全部旋转矩阵 R**，每行一个格子。用法：`U = R · Z`（s9_2 先把 Z 除以各轴标准差），Z 在 [`toy_models/subjects`](../toy_models/subjects) |
| [`W6A_local_sweep_by_model.csv.gz`](W6A_local_sweep_by_model.csv.gz) | W6A 角度扫描的全部结果：每个模型 × 方法 × 指标一行 |
| [`all_results_by_model.csv.gz`](all_results_by_model.csv.gz) | **全部结果**：每个配置 × 模型 × 次数一行，含 MCC、最低对应相关 `MCC_min`、最大非对应相关 `leak`、余量 `margin` 和三档是否通过 |
| [`all_U_T_correlations.csv.gz`](all_U_T_correlations.csv.gz) | **全部 U–T 相关矩阵**（TEST 被试）。每行一个格子：真实参数 `parameter` 和对应到 `U_axis_matched_to` 的那条 U 轴的相关 |
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型。`config` 开头的 h05、h10 是差分步长（.5、1.0 个标准差） |
| [`W6A_blind_coverage.csv`](W6A_blind_coverage.csv) | 方差分解类指标的盲搜索（严格）。`wrong_objective` 是找到的旋转分数低于监督旋转、却没通过的模型数 |
| [`W6B_blind_coverage.csv`](W6B_blind_coverage.csv) | 交互系数类 |
| [`W6C_blind_coverage_seed31.csv`](W6C_blind_coverage_seed31.csv) | 差分类，288 个配置 |
| [`W6C_blind_coverage_seed73.csv`](W6C_blind_coverage_seed73.csv) | 差分类，锁定的配置换种子 73 |
| [`W6C_blind_coverage_seed101.csv`](W6C_blind_coverage_seed101.csv) | 换种子 101 |
| [`W6D_blind_coverage_seed31.csv`](W6D_blind_coverage_seed31.csv) | 校正 Decoder，72 个配置 |
| [`W6D_blind_coverage_seed73.csv`](W6D_blind_coverage_seed73.csv) | 换种子 73 |
| [`W6D_blind_coverage_seed101.csv`](W6D_blind_coverage_seed101.csv) | 换种子 101 |
| [`W6D_ref_blind_coverage_seed73.csv`](W6D_ref_blind_coverage_seed73.csv) | 同一批检验中的 W6C 对照，种子 73 |
| [`W6D_ref_blind_coverage_seed101.csv`](W6D_ref_blind_coverage_seed101.csv) | 同上，种子 101 |
| [`W6D_alternative_parameters.csv`](W6D_alternative_parameters.csv) | 盲旋转是否对应参数的另一种组合，如 a/(1+b) |
| [`W6C_UT_all30_best.png`](W6C_UT_all30_best.png) | W6C 最好配置在 30 个模型上的 U–T 热图 |

![W6C 最好配置在 30 个模型上的 U–T 热图](W6C_UT_all30_best.png)
