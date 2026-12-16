# Lab 17 — Coordinate-Invariant Structural Discovery

独立于 Lab 15 和 Lab 16 的运行目录。生成模型、NP、冻结 Z、拆分、坐标与历史门槛保持固定。最终输出仍为作用于冻结坐标的正交矩阵 R。

- CI-00 使用 Lab 12 原程序复算 W5col 在两个坐标版本均实用 30/30 的八个固定指标。
- CI-A 同一组真实函数、锚点及实际刺激上的仿射和非线性分解。真 T、纯正交、均匀缩放、T 轴上的不等比缩放、SPD 非轴对齐混合、完整仿射、逐轴及跨轴弯曲、冻结 Decoder 各为独立条件。
- CI-B 对照尺度不变的历史分量、无量纲相互作用、显式度量修正。Oracle A 和 G 只在诊断轨道出现。
- CI-C 对照高阶累积量、投影边际形状及秩依赖。
- CI-D 在分别复评行为与分布目标后，检验它们的固定联合规则。
- CI-E 检查盲估度量、原估计与位置依赖度量在弯曲条件下的敏感度。
- CI-F 构造保持观察律的参数重写，分开正交可行性与观测识别。
- CI-G 在同一冻结面板复跑三个预注册种子。正式 T1 确认从全模型通过的固定候选开始。VAL-A/VAL-D 与 TEST 保持隔离，所有盲结果先锁。

对 $A=QS$，将坐标对齐到 polar 因子 Q 后，作用于真实轴的是 $B=Q S Q^\top$。以 $D=\operatorname{diag}(B)$ 分出 T 轴缩放与 $D^{-1/2}BD^{-1/2}$ 的非轴对齐 SPD 混合；后者经行列式归一去除体积缩放，只表示一种预注册的剪切对照。实际路径用 $Q S^t$。按相同右乘坐标对齐的扰动扫描区别参考轴与方向竞争者。[Polar decomposition](https://nhigham.com/2020/07/28/what-is-the-polar-decomposition/comment-page-1/)

除非另有报告，轨道使用最多两个 CPU worker、单 BLAS 线程，结果与 ZIP 写入 Lab 17 独立输出。

[首阶段结果](README_RESULTS.md) · [运行记录](EXPERIMENT_LOG.md) · [归档校验](reports/VERIFICATION.json)
