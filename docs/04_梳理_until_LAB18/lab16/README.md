# Lab 16　好的正交旋转是否存在

**结果**：30/30 个模型都存在满足严格标准的正交旋转。

详细说明见[总结](../README.md)第 7 节；完整报告见 [16_orthogonal_recovery/README_RESULTS.md](../../../metric_lab/16_orthogonal_recovery/README_RESULTS.md)、[16_orthogonal_recovery/README.md](../../../metric_lab/16_orthogonal_recovery/README.md)。

| 文件 | 内容 |
|---|---|
| [`feasible_rotations.csv`](feasible_rotations.csv) | 找到的合格旋转矩阵，`fitted_on` 是在哪些被试上找的 |
| [`feasible_U_T_correlations.csv`](feasible_U_T_correlations.csv) | 这些旋转的 U–T 相关 |
| [`orthogonal_feasibility.csv`](orthogonal_feasibility.csv) | 两种坐标下的总计 |
| [`orthogonal_feasibility_by_model.csv`](orthogonal_feasibility_by_model.csv) | 每个模型找到的旋转的 MCC、非对应相关、余量 |
| [`angular_stability.csv`](angular_stability.csv) | 旋转偏多少度仍能通过 |
| [`true_function_vs_decoder.csv`](true_function_vs_decoder.csv) | 出现更低分旋转的模型数：`oracle` 真实函数，`decoder` 网络 |
| [`metrics_passing_on_true_function.csv`](metrics_passing_on_true_function.csv) | Lab 12 中在真实函数上全部通过的指标数 |
| [`pullback_summary.csv`](pullback_summary.csv) | 把目标按坐标变形搬动后，出现更低分旋转的模型数 |
| [`kurtosis_three_subsamples.csv`](kurtosis_three_subsamples.csv) | 只看 Z 峰度的对照（ICA 类），三份互斥被试 |
| [`local_information.csv`](local_information.csv) | 每个被试的数据能否在局部确定全部参数 |
