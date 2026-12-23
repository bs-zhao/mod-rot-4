# Lab 15a　Z 的弯曲从哪里来

**结果**：弯曲越大越容易失败；β 越小弯曲越小；但小 β 没有带来更多恢复。这里的成绩是诊断，不是新方法。

详细说明见[总结](../README.md)第 7 节；完整报告见 [15_z_bending/README_RESULTS.md](../../../metric_lab/15_z_bending/README_RESULTS.md)、[15_z_bending/README.md](../../../metric_lab/15_z_bending/README.md)。

| 文件 | 内容 |
|---|---|
| [`results_bend_all_runs.csv`](results_bend_all_runs.csv) | 每个网络每个轴的方差分解：`linear` 线性，`own` 自身弯曲，`cross` 跨轴弯曲，`rest` 剩余 |
| [`results_dose.csv`](results_dose.csv) | 人为缩小弯曲（`step`）后再搜索的成绩，两个搜索种子 |
| [`results_ladder.csv`](results_ladder.csv) | 把潜变量从真实 T 逐步换成 Z |
| [`results_recovery.csv`](results_recovery.csv) | 不同 β 的网络上的盲恢复 |
| [`results_whiten.csv`](results_whiten.csv) | 先对 Z 做白化再搜索 |
| [`results_Z3.csv`](results_Z3.csv) | 用收缩公式预测弯曲，和实际弯曲比较 |
