# Lab 18-P 结果

实用目标采用 MCC ≥ .80、最大非对应相关 ≤ .40、最小参数分离 margin > 0。所有实验使用 30 个冻结模型。正式首轮中，实际配对的最佳固定配置达到 21/30，L 子面板最高 10/15。纯 UU 的最佳值为 12/30。历史笛卡尔积在同样点数和搜索预算下最高 21/30，L 最高 11/15。

[首轮逐固定配置结果](reports/POH01R/fixed_coverage.csv) · [连续指标与历史基线](reports/POH01R/lab14_locked_baseline.csv)

## 三种子固定配置

表中各列均为不依据 TEST 选择旋转的 VAL-D 输出。交集统计三个种子均达门槛的同一批模型。

| 固定规则 | 测度 | 面板 | 实用 31 / 73 / 101 | 实用交集 | 严格 31 / 73 / 101 | 严格交集 |
|---|---|---|---:|---:|---:|---:|
| `FC[UX.RWGL&#124;UU.GL.S0.03]` | cartesian | L | 10 / 12 / 10 | 10/15 | 8 / 9 / 9 | 8/15 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]` | cartesian | L | 10 / 9 / 9 | 9/15 | 7 / 7 / 7 | 7/15 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]+0.3ZI` | cartesian | L | 10 / 7 / 9 | 6/15 | 7 / 5 / 8 | 4/15 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]` | cartesian | all | 20 / 21 / 20 | 19/30 | 16 / 17 / 17 | 16/30 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]` | cartesian | all | 20 / 19 / 18 | 18/30 | 15 / 15 / 14 | 14/30 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]+0.3ZI` | cartesian | all | 21 / 18 / 22 | 15/30 | 17 / 14 / 19 | 12/30 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]` | paired | L | 10 / 11 / 10 | 10/15 | 8 / 9 / 9 | 8/15 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]` | paired | L | 10 / 9 / 8 | 8/15 | 8 / 6 / 7 | 5/15 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]+0.3ZI` | paired | L | 10 / 6 / 9 | 5/15 | 6 / 5 / 8 | 4/15 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]` | paired | all | 20 / 21 / 20 | 20/30 | 16 / 17 / 17 | 16/30 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]` | paired | all | 20 / 19 / 17 | 17/30 | 16 / 14 / 14 | 12/30 |
| `FC[UX.RWGL&#124;UU.GL.S0.03]+0.3ZI` | paired | all | 21 / 17 / 21 | 14/30 | 16 / 13 / 18 | 11/30 |

全 30 模型固定推荐为 `FC[UX.RWGL|UU.GL.S0.03]`，s9，实际配对。其三种子实用交集为 20/30，最差种子 MCC 均值 0.876，最差种子的最大泄漏 0.697，最小 margin -0.090。
L 组固定推荐为 `FC[UX.RWGL|UU.GL.S0.03]`，s9，实用交集 10/15。

同一冻结 TEST 面板用于三次评价。TRAIN、VAL-A、VAL-D 各自在三个种子间逐模型均无被试重叠。后两轮每模型使用 512 个 TRAIN 被试，每人最多 64 个实际试次。VAL-A 与 VAL-D 每轮各使用 236 个被试。冻结 Z 来自该被试的原始全 context，属于面板内稳定性检验。

Lab 14 的既有锁定输出在本协议实用门槛下，TRAIN 输出为 26/30、L 组 13/15，VAL-D 输出为 27/30、L 组 14/15。该对照使用原来的实际试次代理回归、估计预算及候选。

共同题库的四个模型逐被试通过真实行核验。等权全题库的两种积分对照达到机器浮点精度。M4 初版的验证状态在初次锁后复核中更正。POH01R 以 TRAIN 中拟合的同一个 ZI 状态重算两个 VAL 拆分，1,560 个 TRAIN 旋转逐元素相同。此后全部确认沿用该规则。

[三种子结果](reports/POH02/seed_robustness.csv) · [逐模型连续指标](reports/POH02/per_model_confirmation.csv) · [被试重叠校验](reports/POH02/subject_overlap.csv) · [固定公式](FIXED_METRIC.md) · [复现命令](REPRODUCE.md)

种子 101 作为预定的矩阵导出，包含 30 个正交 R。所有 540 个确认矩阵的最大正交误差为 1.30e-14。

[R 矩阵 NPZ](reports/POH02/final_rotations_seed101.npz) · [完整汇总 ZIP 校验](reports/POH02/archive.json)

两个实用全覆盖目标均未达到。

严格 T0 未达到，T1 未启动。
