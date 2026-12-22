# Lab 12（Wave 5）结果总览

> 协议在 [README.md](README.md)（保持原样，不改）。本文件只汇总三次运行的结果。
> 运行日期：2026-12-10 至 12-11。代码与协议版本：提交 219fbcb。30 个模型 = 12 个 C/CR + 18 个 A。
> 汇总表在 [results/](results/)；完整输出（缓存、盲搜索矩阵、日志）在 `outputs/metric_lab/12_functional_structure/<run-id>/`，不进仓库。

## 0. 一眼看懂

**结论：新的导数矩指标没有超过上一波锁定的 RW-GL。盲搜索最好的固定配置仍是 RW-GL（s9）18/30。**

解析函数上，有 12 个"指标 × 坐标系"组合在全局搜索里 30/30 都找回了真值轴。所以只要导数准确，指标本身是够用的。分数是在换成冻结解码器推断的导数之后掉下来的：推断端没有一个指标在局部扫描上 30/30，盲搜索最高 18/30。

| 运行 | 设置 | 解析端局部扫描 30/30 的指标 | 解析端全局搜索 30/30 的组合 | 推断端局部扫描最好 | 盲搜索最好（固定配置） | 盲搜索并集* |
|---|---|---:|---:|---:|---:|---:|
| W5pilot | 三阶导数，全部题目 | 38 / 1079 | 12 / 75 | 20/30 | RW-GL s9 18/30 | 26/30 |
| W5col | 二阶导数，只取列（`--bank-mask col`） | 40 / 1079 | 17 / 67 | 20/30 | RW-GL s9 18/30 | 26/30 |
| W5robust | 裁掉最大 1% 曲率（`--clip-quantile .99`），只跑 screen | 42 / 1079 | — | 20/30 | — | — |

\* 并集是事后拼接，不是一个方法，只说明还有哪些模型从来没被任何候选找回过。

单个模型"通过" = TEST 上 MCC ≥ 监督旋转的 MCC − 0.05，**且** leak_max < 0.2（C1 C2 C3 A2 A6 A9 及其 L 版）或 < 0.3（其余模型）。局部扫描的"通过"用 `marginal` 标准：每个轴子集的扫描最小值都落在真值轴附近，平坦曲线算失败。

## 1. 做法

按协议的阶段顺序：prepare → oracle-cache → oracle-screen → oracle-rank → infer-cache → screen → shortlist → oracle-search → blind → lock → evaluate → report。

- 指标库：671 个新条目（含 2 个对照 RW-GL、E02）加 415 个历史 L03/L06 条目；实际排名 1079 个。
- 坐标系：s9 = 原始 Z；s9_2 = 按所有被试标准化的 Z。
- 数据：A 系列读取 Lab 11 `A18r1` 的 payload / eval_only，老 12 个读取 Lab 08 `W2r1`。R* 来自这些 eval_only 文件，也就是已有的 S8 / S8_2 结果。
- 种子：积分种子 31、搜索种子 31，预算 P，各一次。
- 唯一改动：并行数从 3 提到 8。只影响速度，不影响结果。
- 单元测试 `test_structure.py` 7/7 通过；所有日志都没有 Traceback。

## 2. 局部扫描（解析 vs 推断）

围绕真值轴（解析端）或 R*（推断端）做 0–90° 的 Givens 扫描，另加 128 个随机旋转。

| 指标 | 变体 | 解析 | 推断 | 两者都过 |
|---|---|---:|---:|---:|
| L03\|SL0.UXUU.e0.01（历史） | s9 | 30 | 19 | 19 |
| RW-GL（对照） | s9 | 24 | 20 | 18 |
| ADAPT.0.1[UX.global+UU]（新） | s9_2 | 30 | 17 | 17 |
| L03\|Fz.A+B+C（历史） | s9_2 | 22 | 18 | 15 |
| E02（对照） | s9_2 | 12 | 18 | 6 |

W5col 和 W5robust 让解析端多过了几个指标，但推断端的最好成绩没变，仍是 20/30。

## 3. 盲搜索（W5pilot，75 个候选）

| 指标 | 变体 | 通过 | MCC 中位数 |
|---|---|---:|---:|
| RW-GL | s9 | **18** | .898 |
| RW-GL | s9_2 | 16 | .879 |
| E02 | s9_2 | 15 | .929 |
| L03\|F1.A+B (plain) | s9 | 15 | .869 |
| F.0.5[UX.global+UU]（最好的新指标） | s9 | 15 | .849 |
| ADAPT.0.1[UX.col+UU]（新） | s9 | 14 | .852 |

- RW-GL s9 失败的 12 个模型：A1、A3、A7、A8、A10、A11 及其 L 版本，再加 CR4。
- 任何候选都找不回的 4 个：A10、A10L、A11L、A8L。
- W5col 的盲搜索排名与 W5pilot 基本相同，RW-GL s9 仍是 18/30，失败模型也一样。
- `blind_lock.json` 只冻结候选清单、种子、缓存和盲搜索文件的哈希，没有选出单一的获胜指标。

## 4. 解释与下一步

1. 解析函数上全局搜索就能 30/30，所以问题不在搜索算法，也不缺合适的指标。
2. 损失出在"解码器推断出的导数"和"真实函数的导数"不一致。只取列、裁剪极端曲率都没有改善推断端。
3. 后续 Lab 13 的 W6D 诊断表明，这种不一致来自 Z 与 T 之间的坐标弯曲，而不是解码器训练误差。

## 5. 文件

| 路径 | 内容 |
|---|---|
| `results/W5pilot/oracle_rank.csv` | 解析端局部扫描排名（1079 个指标） |
| `results/W5pilot/screen_rank.csv` | 解析 vs 推断局部扫描，两个变体 |
| `results/W5pilot/oracle_coverage.csv` | 解析端全局搜索，每个模型 |
| `results/W5pilot/coverage.csv` | 盲搜索，每个候选的通过模型数 |
| `results/W5pilot/toy_coverage.csv` | 盲搜索，每个候选 × 模型 |
| `results/W5pilot/blind_recovery.csv` | 盲搜索逐行指标（MCC、leak、与 R* 的距离、失败类型） |
| `results/W5pilot/blind_lock.json` | 锁定时的哈希 |
| `results/W5pilot/heatmaps/UT_top3_*.png` | 每个模型前 3 个不同指标的 U–T 相关热图 |
| `results/W5col/` | 同上（无热图） |
| `results/W5robust/` | 只有 oracle_rank 和 screen_rank |

原始压缩包：`outputs/metric_lab/12_functional_structure/W5pilot_key.zip`（162 个文件，5 MB）。
