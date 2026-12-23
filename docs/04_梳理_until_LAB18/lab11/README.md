# Lab 11　锁定规则用于 18 个 A 系列模型

**结果**：严格 5/18（A6、A9、A2L、A6L、A9L）；粗略 14–15/18（s9）。

详细说明见[总结](../README.md)第 7 节；完整报告见 [11_a_series_w4/README.md](../../../metric_lab/11_a_series_w4/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_results_by_model.csv.gz`](all_results_by_model.csv.gz) | **全部结果**：每个配置 × 模型 × 次数一行，含 MCC、最低对应相关 `MCC_min`、最大非对应相关 `leak`、余量 `margin` 和三档是否通过 |
| [`all_U_T_correlations.csv.gz`](all_U_T_correlations.csv.gz) | **全部 U–T 相关矩阵**（TEST 被试）。每行一个格子：真实参数 `parameter` 和对应到 `U_axis_matched_to` 的那条 U 轴的相关 |
| [`all_rotations.csv.gz`](all_rotations.csv.gz) | **全部旋转矩阵 R**，每行一个格子。用法：`U = R · Z`（s9_2 先把 Z 除以各轴标准差），Z 在 [`toy_models/subjects`](../toy_models/subjects) |
| [`summary.csv`](summary.csv) | 每个模型 × 坐标：通过次数、MCC、监督上限、非对应相关、对照方法的通过次数。`E02_undefined` 是 E02 无法计算的次数 |
| [`runs.csv`](runs.csv) | 每个网络的 R² 和监督上限 |
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型 |
