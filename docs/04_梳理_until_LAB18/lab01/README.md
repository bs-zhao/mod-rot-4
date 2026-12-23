# Lab 01　弯曲能量的计算工具

**结果**：三条路计算弯曲能量矩阵：真实公式求导、冻结 Decoder 求导、只用 (Z, Y) 拟合。没有恢复成绩，数据是真实函数求导和网络求导的比较。数学定义见 [弯曲能量说明](../../01_metrics/01_hessian_mean_squared_curvature_energy.md)。

详细说明见[总结](../README.md)第 7 节；完整报告见 [01_hessian_curvature_energy/README.md](../../../metric_lab/01_hessian_curvature_energy/README.md)。

| 文件 | 内容 |
|---|---|
| [`analytic_vs_inferred_correlations.csv.gz`](analytic_vs_inferred_correlations.csv.gz) | C1、C3、CR3、CR4、CR5 的早期网络上，每个指标用真实函数算和用网络算的相关、误差，以及两边选出的最优旋转 |
