# Lab 11　锁定规则用于 18 个 A 系列模型

**结果**：严格 5/18（A6、A9、A2L、A6L、A9L）；粗略 14–15/18（s9）。

详细说明见[总结](../README.md)第 7 节；完整报告见 [11_a_series_w4/README.md](../../../metric_lab/11_a_series_w4/README.md)。

| 文件 | 内容 |
|---|---|
| [`summary.csv`](summary.csv) | 每个模型 × 坐标：通过次数、MCC、监督上限、非对应相关、对照方法的通过次数。`E02_undefined` 是 E02 无法计算的次数 |
| [`runs.csv`](runs.csv) | 每个网络的 R² 和监督上限 |
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型 |
