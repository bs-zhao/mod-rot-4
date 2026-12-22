# Lab 13 结果表

由本地 `outputs/metric_lab/13_sobol_rotation/` 复制而来，解释见 [README_RESULTS.md](../README_RESULTS.md)。

| 文件夹 | 内容 |
|---|---|
| `W6A` | 1629 个指标的初筛与 157 个配置的盲搜索：成绩、覆盖数、旋转矩阵、相关矩阵。`margin_screen.csv.gz` 是压缩的初筛明细 |
| `W6A_D` | 错误旋转的独立复核，每个模型一个 CSV |
| `W6B` | 交互稀疏指标的盲搜索 |
| `W6C` | 有限步长差分：种子 31 的全部配置，种子 73、101 的确认，以及桥接诊断 |
| `W6D` | 用观测数据校正 Decoder：同上，`sources/` 是曲率误差来源诊断 |
| `W6D_ref` | 新种子上不校正的对照 |

`i<积分种子>_s<搜索种子>` 标明随机种子。`W6C` 的 `recovery_correlations.npz` 与 `corr_i31_s31.npz` 同源。没有复制的：中间缓存、逐模型初筛明细、运行日志。
