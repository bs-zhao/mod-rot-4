# Lab 03　指标在真实函数和网络上是否一致

**结果**：C 系列一致，CR 系列不一致；没有一个指标在 12 个模型上都合格。

详细说明见[总结](../README.md)第 7 节；完整报告见 [03_s9_metric_curves/README.md](../../../metric_lab/03_s9_metric_curves/README.md)。

| 文件 | 内容 |
|---|---|
| [`pass_counts_binary.csv`](pass_counts_binary.csv) | 选择版每个模型合格的指标数。`nn` 是网络，`oracle` 是真实函数，`both` 是两者都合格；`perfect` 是最优角都在 0/90°，`marginal` 允许差 15° |
| [`pass_counts_continuous.csv`](pass_counts_continuous.csv) | 同上，连续版 |
| [`metric_pass_binary.csv`](metric_pass_binary.csv) | 每个指标在多少个库上合格，选择版 |
| [`metric_pass_continuous.csv`](metric_pass_continuous.csv) | 同上，连续版 |
| [`key_metrics_pearson.csv`](key_metrics_pearson.csv) | 主要指标：真实函数曲线和网络曲线的相关（每个模型两列，依次为 s9、s9_2） |
| [`z_to_t_regression_summary.csv`](z_to_t_regression_summary.csv) | 由 Z 预测 T 的 R²，线性和二次 |
