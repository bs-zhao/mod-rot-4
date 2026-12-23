# Lab 15 — results

Recovery requires the frozen MCC and strict leakage rules. Missing jobs remain in the denominator.

| Wave | Stage | Jobs completed | Best fixed TRAIN (post-lock development) | Best fixed VAL-D | T1 |
|---|---|---:|---|---|---|
| [DSC00](reports/DSC00/wave_summary.json) | smoke | 12/12 | Unrun | Unrun | Unrun |
| [DSCA01](reports/DSCA01/wave_summary.json) | P0 | 60/60 | `raw__square__interaction` s9_2 6/30 | `gmm__square__lq` s9 5/30 | Unrun |
| [DSCA02](reports/DSCA02/wave_summary.json) | P1 | 60/60 | `compact__cross__ajd` s9_2 7/30 | `compact__cross__ajd` s9_2 7/30 | Unrun |
| [DSCB01](reports/DSCB01/wave_summary.json) | all 30 | 60/60 | Unrun | Unrun | Unrun |
| [DSCC01](reports/DSCC01/wave_summary.json) | all 30 | 30/30 | `FD_1__ajd` s9 5/30 | `FD_1__ajd` s9 4/30 | Unrun |
| [DSCD01](reports/DSCD01/wave_summary.json) | all 30 | 30/30 | `P1_J2__ajd` s9 0/30 | `P1_J2__ajd` s9 0/30 | Unrun |
| [DSCE01](reports/DSCE01/wave_summary.json) | all 30 | 30/30 | `tangent_0.0001__ajd` s9 5/30 | `tangent_0.0001__ajd` s9 5/30 | Unrun |
| [DSCF01](reports/DSCF01/wave_summary.json) | all 30 | 30/30 | `worst_regret__ajd` s9 7/30 | `worst_regret__ajd` s9 7/30 | Unrun |
| [DSCA03](reports/DSCA03/wave_summary.json) | all 30 | 30/30 | `H__sl0` s9 4/30 | `H_cross__ajd` s9 6/30 | Unrun |
| [DSCC02](reports/DSCC02/wave_summary.json) | all 30 | 30/30 | `AD__UX` s9 7/30 | `AD__UX` s9 6/30 | Unrun |
| [DSCF02](reports/DSCF02/wave_summary.json) | all 30 | 30/30 | `latent_only__kurtosis` s9 10/30 | `latent_only__kurtosis` s9 10/30 | Unrun |



## 交接结果

全部 30 个冻结模型进入每条主路线的分母。十一波共 402 项主任务均落盘并核验候选锁。全量检查了 45,109 个已保存的旋转矩阵及搜索候选，最大 Frobenius 正交误差为 4.39e-15。16 项验收测试通过。详见 [归档与旋转校验](reports/VERIFICATION.json) 和 [跨波次交接](reports/DSC_HANDOFF/README.md)。

- **DSC-A** 在两个历史坐标版本上完成 P0 与 P1。P1 的跨半样本 compact 弱形式联合对角化在 s9_2 上为 7/30，VAL-D 重排仍为 7/30。P1 在 VAL-A 盲选的是 s9 的加权 Gaussian Stein 梯度融合，VAL-D 为 6/30。修正后的全 TRAIN 被试 Riesz 在 VAL-D 最佳为 6/30，VAL-A 盲选的刺激条件一阶目标为 2/30。两项盲选配置各导出了 30 个正交矩阵。
- **更正** 初期 Riesz 的矩目标在压平时调换了刺激基与潜变量测试基的索引。DSCA01 和 DSCA02 的 Riesz 行无效，旧锁和 ZIP 原样保留。DSCA03 已按正确顺序重跑，独立相关刺激数学验收通过。DSCF01 排除了失效的 Riesz 块。
- **DSC-B/C** 严格点云支持覆盖 TRAIN 的 1,888/1,920 个锚点，VAL-D 为 1,804/1,920。单独二阶的局部 SmoothHess 固定结果为 5/30，与固定步长差分持平。混合导数扩展中，UX 目标的 AD、同支持 AD 和真实点云微分都为 TRAIN 7/30、VAL-D 6/30。固定题库使用实际刺激梯度对比。
- **DSC-D/E** 三类已试代理各有 4/30 个模型至少核验过一次 VAL-D 预测非劣效，代理旋转均未通过恢复标准。法向曲率最佳 4/30，切向对照为 5/30。VAL-D 法向能量份额的中位数约为 9%。
- **DSC-F** 仅用 D 轨道弱矩的最坏相对损失融合在 TRAIN 和 VAL-D 均为 7/30。纯潜变量正交峰度在两版坐标的初始对照均为 10/30，裁剪后的同预算对照仍为 TRAIN 和 VAL-D 各 10/30。将弱曲率作为近最优分布解的附加约束，最佳为 TRAIN 7/30、VAL-D 4/30。后一个配置有 12 个模型具备满足 VAL-D 约束的候选，分母仍为 30。
- **锁后诊断** 三次 V→T 桥接在 30/30 个模型降低了 TEST 映射均方误差。真坐标下有 24 个模型的 AJD 目标可计算并且存在变化，这 24 个模型均出现比原轴更低的盲目标值。在匹配测度的低预算核验中，弱形式对实际响应与冻结 Decoder 的有符号矩通常方向相似，但冻结 Decoder 的弱形式矩与其匹配 AD 积分差异较大。结果分别支持估计误差和旋转目标结构偏差。面板的数学不可识别性仍未判定。[桥接结果](reports/DSCE_EVAL/bridge_diagnostics.csv) · [匹配测度对照](reports/DSC_MATCHED/matched_measure.csv)

**T0 未达成，T1 的 270 次确认未启动。** 这些结果来自固定开发面板，独立复评按被试拆分，条件是原冻结全上下文 Z。正式波次覆盖登记的预算。DSC-A 的额外密度估计网格、DSC-D 的更多代理族和完整惩罚路径、DSC-E 的代理几何与连接可积性分析仍属未运行项。已测试的点云支持、代理平滑、法向投影、刺激混合导数及潜分布约束，均未消除固定旋转目标的恢复差距。
