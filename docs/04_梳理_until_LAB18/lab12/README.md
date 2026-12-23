# Lab 12　大规模指标库

**结果**：真实函数上有指标 30/30；网络上盲搜索最好仍是 RW-GL，严格 18/30。

详细说明见[总结](../README.md)第 7 节；完整报告见 [12_functional_structure/README_RESULTS.md](../../../metric_lab/12_functional_structure/README_RESULTS.md)、[12_functional_structure/README.md](../../../metric_lab/12_functional_structure/README.md)。

| 文件 | 内容 |
|---|---|
| [`true_function_global_search.csv`](true_function_global_search.csv) | 在真实函数上全局搜索，每个指标通过多少个模型 |
| [`local_sweep_top100.csv`](local_sweep_top100.csv) | 角度扫描最好的 100 行：`O` 真实函数，`I` 网络，`both` 两者都合格 |
| [`blind_coverage_W5pilot.csv`](blind_coverage_W5pilot.csv) | 75 个配置的盲搜索成绩（严格） |
| [`blind_coverage_W5col.csv`](blind_coverage_W5col.csv) | 另一轮 67 个配置 |
| [`all_configs_three_standards.csv`](all_configs_three_standards.csv) | 所有盲搜索配置在三档标准下的成绩。列：`frame` 坐标，`config` 配置，`runs` 次数；`rough` / `higher` / `strict` 分别是粗略、较高、严格；`_min`、`_max` 是单次通过模型数的范围，`_all_runs` 是每次都通过的模型数，`_3plus_params` 只算 3 个以上参数的模型。`CTRL.RWGL` 即 RW-GL |
