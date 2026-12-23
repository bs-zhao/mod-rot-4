# Lab 12　大规模指标库

**结果**：真实函数上有指标 30/30；网络上盲搜索最好仍是 RW-GL，严格 18/30。

详细说明见[总结](../README.md)第 7 节；完整报告见 [12_functional_structure/README_RESULTS.md](../../../metric_lab/12_functional_structure/README_RESULTS.md)、[12_functional_structure/README.md](../../../metric_lab/12_functional_structure/README.md)。

| 文件 | 内容 |
|---|---|
| [`local_sweep_by_model_W5pilot.csv.gz`](local_sweep_by_model_W5pilot.csv.gz) | W5pilot 轮角度扫描的全部结果：每个模型 × 坐标 × 指标一行。`O_` 真实函数，`I_` 网络，`perfect`/`marginal` 是否合格，`pearson` 两条曲线的相关 |
| [`local_sweep_by_model_W5col.csv.gz`](local_sweep_by_model_W5col.csv.gz) | W5col 轮角度扫描的全部结果：每个模型 × 坐标 × 指标一行。`O_` 真实函数，`I_` 网络，`perfect`/`marginal` 是否合格，`pearson` 两条曲线的相关 |
| [`local_sweep_by_model_W5robust.csv.gz`](local_sweep_by_model_W5robust.csv.gz) | W5robust 轮角度扫描的全部结果：每个模型 × 坐标 × 指标一行。`O_` 真实函数，`I_` 网络，`perfect`/`marginal` 是否合格，`pearson` 两条曲线的相关 |
| [`all_results_by_model.csv.gz`](all_results_by_model.csv.gz) | **全部结果**：每个配置 × 模型 × 次数一行，含 MCC、最低对应相关 `MCC_min`、最大非对应相关 `leak`、余量 `margin` 和三档是否通过 |
| [`all_U_T_correlations.csv.gz`](all_U_T_correlations.csv.gz) | **全部 U–T 相关矩阵**（TEST 被试）。每行一个格子：真实参数 `parameter` 和对应到 `U_axis_matched_to` 的那条 U 轴的相关 |
| [`all_rotations.csv.gz`](all_rotations.csv.gz) | **全部旋转矩阵 R**，每行一个格子。用法：`U = R · Z`（s9_2 先把 Z 除以各轴标准差），Z 在 [`toy_models/subjects`](../toy_models/subjects) |
| [`true_function_global_search.csv`](true_function_global_search.csv) | 在真实函数上全局搜索，每个指标通过多少个模型 |
| [`local_sweep_top100.csv`](local_sweep_top100.csv) | 角度扫描最好的 100 行：`O` 真实函数，`I` 网络，`both` 两者都合格 |
| [`blind_coverage_W5pilot.csv`](blind_coverage_W5pilot.csv) | 75 个配置的盲搜索成绩（严格） |
| [`blind_coverage_W5col.csv`](blind_coverage_W5col.csv) | 另一轮 67 个配置 |
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型。`CTRL.RWGL` 即 RW-GL |
