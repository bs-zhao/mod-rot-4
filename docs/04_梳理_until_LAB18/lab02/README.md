# Lab 02　第一次盲搜索（C1、C2、C3、CR4）

**结果**：没有一个指标适用于全部四个模型；三项融合 F3 接近监督上限，但换成新网络后 C3 失败。

详细说明见[总结](../README.md)第 7 节；完整报告见 [02_blind_nn_rotation/README.md](../../../metric_lab/02_blind_nn_rotation/README.md)。

| 文件 | 内容 |
|---|---|
| [`fusion_F1_F2_F3.txt`](fusion_F1_F2_F3.txt) | 单个指标和三种融合的成绩：平均对应相关（MCC）、最大非对应相关（leak 的第二个数）、监督上限（ceiling） |
| [`blind_parameter_choice.txt`](blind_parameter_choice.txt) | 不看 T 选择指标参数的结果 |
| [`frozen_test_new_networks.txt`](frozen_test_new_networks.txt) | 写死配方后，在重新训练的网络上测试 |
| [`other_metrics.txt`](other_metrics.txt) | 其他候选指标 |
| [`big_grid_analysis_network1.txt`](big_grid_analysis_network1.txt) | 大网格（132 指标 × 16 推断 × 4 模型）的汇总，第一个网络 |
| [`big_grid_analysis_network2.txt`](big_grid_analysis_network2.txt) | 同上，加入重新训练的第二个网络 |
| [`big_grid_both_networks.txt`](big_grid_both_networks.txt) | 在两个网络上都较好的组合 |
| [`heatF_C1.png`](heatF_C1.png) | C1 的 U–T 相关热图 |
| [`heatF_C2.png`](heatF_C2.png) | C2 |
| [`heatF_C3.png`](heatF_C3.png) | C3 |
| [`heatF_CR4.png`](heatF_CR4.png) | CR4 |

![C1 的 U–T 相关热图](heatF_C1.png)

![C2](heatF_C2.png)

![C3](heatF_C3.png)

![CR4](heatF_CR4.png)
