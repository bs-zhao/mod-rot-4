# Lab 07　统一基准：失败出在哪里

**结果**：真实函数上有 53–58 个指标在一类的 12 个库全部完美，换成 Decoder 后 0 个。

详细说明见[总结](../README.md)第 7 节；完整报告见 [07_unified_benchmark/README.md](../../../metric_lab/07_unified_benchmark/README.md)。

| 文件 | 内容 |
|---|---|
| [`class_pass_counts.csv`](class_pass_counts.csv) | 各取点方式下合格的指标数。`O` 真实函数，`I` 网络；`cls` B 选择版、C 连续版 |
| [`fourway.csv`](fourway.csv) | 真实函数和网络合格与否的四种组合各有多少 |
| [`failure_table.csv`](failure_table.csv) | 每个模型：真实函数的合格数，以及换成 Decoder（D）、多项式代理（S）、正交映射（BO）、仿射映射（BA）后保留的比例 |
| [`representation_diagnostics.csv`](representation_diagnostics.csv) | Z 的分布、由 Z 预测 T 的 R²、监督旋转成绩 |
| [`bridge_interpolation.png`](bridge_interpolation.png) | 从真实函数逐步过渡到 Decoder 时，合格比例怎样下降 |

![从真实函数逐步过渡到 Decoder 时，合格比例怎样下降](bridge_interpolation.png)
