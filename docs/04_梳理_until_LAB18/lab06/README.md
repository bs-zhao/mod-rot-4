# Lab 06　第一波系统筛选

**结果**：262 个指标没有一个在 17 个库上全部合格；CR 上真实函数合格率 40%，网络 4%。

详细说明见[总结](../README.md)第 7 节；完整报告见 [06_wave1_screen/README.md](../../../metric_lab/06_wave1_screen/README.md)。

| 文件 | 内容 |
|---|---|
| [`metric_pass_counts.csv`](metric_pass_counts.csv) | 每个指标合格的库数（logit，Q01，自动求导，允许差 15°）。`analytic` 真实函数，`decoder` 网络，`both` 两者都合格；`_C` 共 8 个库，`_CR` 共 9 个库 |
