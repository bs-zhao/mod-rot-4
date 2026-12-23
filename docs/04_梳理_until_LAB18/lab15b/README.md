# Lab 15b　数据支持的曲率估计（DSC）

**结果**：严格最好 7/30，不如 Lab 14。只看 Z 峰度的对照（ICA 类）为 10/30。

详细说明见[总结](../README.md)第 7 节；完整报告见 [15_data_supported_curvature/README_RESULTS.md](../../../metric_lab/15_data_supported_curvature/README_RESULTS.md)、[15_data_supported_curvature/README.md](../../../metric_lab/15_data_supported_curvature/README.md)。

| 文件 | 内容 |
|---|---|
| [`all_results_by_model.csv.gz`](all_results_by_model.csv.gz) | **全部结果**：每个配置 × 模型一行，含 MCC、最低对应、最大非对应、余量、粗略和较高标准是否通过（事后重算；`rough`、`higher`） |
| [`all_U_T_correlations.csv.gz`](all_U_T_correlations.csv.gz) | **全部 U–T 相关矩阵**（TEST 被试）。每行一个格子：真实参数 `parameter` 和对应到 `U_axis_matched_to` 的那条 U 轴的相关 |
| [`all_rotations.csv.gz`](all_rotations.csv.gz) | **全部旋转矩阵 R**，每行一个格子。用法：`U = R · Z`（s9_2 先把 Z 除以各轴标准差），Z 在 [`toy_models/subjects`](../toy_models/subjects) |
| [`waves.csv`](waves.csv) | 十一波各自完成的任务数和最好配置 |
| [`all_configs_rough_and_higher.csv`](all_configs_rough_and_higher.csv) | 所有配置在粗略（`rough`）和较高（`high`）标准下的成绩；`ica_type` 标出 ICA 类 |
| [`direct_family_comparison.csv`](direct_family_comparison.csv) | 直接估计类方法的比较 |
| [`DSCA01_coverage.csv`](DSCA01_coverage.csv) | DSCA01 波每个配置的严格通过数（其中 Riesz 行因索引错误无效） |
| [`DSCA02_coverage.csv`](DSCA02_coverage.csv) | DSCA02 波每个配置的严格通过数（其中 Riesz 行因索引错误无效） |
| [`DSCA03_coverage.csv`](DSCA03_coverage.csv) | DSCA03 波每个配置的严格通过数 |
| [`DSCC01_coverage.csv`](DSCC01_coverage.csv) | DSCC01 波每个配置的严格通过数 |
| [`DSCC02_coverage.csv`](DSCC02_coverage.csv) | DSCC02 波每个配置的严格通过数 |
| [`DSCD01_coverage.csv`](DSCD01_coverage.csv) | DSCD01 波每个配置的严格通过数 |
| [`DSCE01_coverage.csv`](DSCE01_coverage.csv) | DSCE01 波每个配置的严格通过数 |
| [`DSCF01_coverage.csv`](DSCF01_coverage.csv) | DSCF01 波每个配置的严格通过数 |
| [`DSCF02_coverage.csv`](DSCF02_coverage.csv) | DSCF02 波每个配置的严格通过数 |
