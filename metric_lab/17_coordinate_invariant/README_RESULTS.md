# Lab 17 首阶段结果

**独立分支 lab17-coordinate-invariant。固定 30 模型、原冻结 Z 与原恢复门槛。已验证 16 个 key ZIP。** 本阶段未达到统一盲算法 T0，正式 T1 未触发。CI-G 是在同一冻结面板上的三种子重复。

## CI-00 历史八项指标

复算 W5col 已归档的 480 组指标、模型和坐标结果，核对了损失、匹配与迁移门槛。使用原缓存、原 P 预算、原种子新做 240 个确定性 Oracle 搜索，并分别评估两版 V，所得 480 条实用判定和已归档损失一致。八项指标在两版再次均为 30/30。见 [复算](reports/CI00/coverage.csv) 与 [新搜索](reports/CI00_fresh/coverage.csv)。

## CI-A 哪些失真破坏历史目标

以下数字是对每个指标，在 30 个模型中出现至少一个更低分 Haar 探针的模型数。八项指标的结果呈范围。共同库为 64 个 Haar 探针、10° 和 20° 平面探针，并单独报告这一扩展口径。

| 条件 | s9 | s9_2 |
|---|---:|---:|
| 真 T、纯正交、均匀缩放、T 轴不等尺度 | 0 | 0 |
| 行列式一的非轴对齐 SPD 混合 | 6–9 | 8 |
| 完整仿射 | 6–9 | 8 |
| 仿射加逐轴非线性 | 6–11 | 8–12 |
| 仿射加跨轴非线性 | 10–15 | 12–17 |
| 完整三次拉回 | 12–18 | 14–19 |
| 冻结 Decoder | 18–20 | 19–20 |

完整仿射的扩展探针口径为 s9 的 10–17 与 s9_2 的 13–16。即使真 T，扩展库也有 2–6 个模型出现更低的局部探针。在 0.05 步长的实际 $QS^t$ 路径上，分别有 56/240 和 64/240 个模型×指标组合发生 Haar 翻转，最早采样点为 $t=.05$。仅在发生翻转的组内，首次网格点中位数为 .125 和 .10。有限探针下的结果不主张所有对角缩放幅度都保持排序，也不给出连续的临界阈值。

纯正交与真实 $A^\top A$ 修正在能量舍入阈值诊断下恢复同一分数。旧 POOL.lq.1 会把近零能量的机器舍入误差放大。首个 C1 对照的原生正交分数最大差为 0.118，主曲线使用原生计算，舍入控制单独保存。见 [条件统计](reports/CI_SYNTHESIS/affine_condition_summary.csv) 和 [首次翻转](reports/CI_SYNTHESIS/affine_path_summary.csv)。

## CI-B、CI-C、CI-D 与 CI-G

盲进程使用冻结观测导出，行为轨道只增加冻结 Decoder。纯 Z 轨道只取 Z、拆分、scaler。候选全波哈希锁定后，独立评估进程才读取 TEST 真值。VAL-D 只重排固定 TRAIN 候选。以下为三个预注册种子的 VAL-D 旋转按冻结 TEST 核验的通过数。交集指同一模型三个种子全过。

| 固定规则 | 坐标 | 种子 31 / 73 / 101 | 交集 |
|---|---|---|---:|
| 历史 ADAPT 核心 | s9 | 12 / 14 / 14 | 12 |
| 梯度 Gram 修正 | s9 | 15 / 16 / 15 | 15 |
| 梯度 Gram 修正 | s9_2 | 15 / 16 / 15 | 15 |
| 局部 Fisher 修正 | s9 | 15 / 15 / 16 | 15 |
| 全局 Fisher 修正 | s9_2 | 15 / 15 / 16 | 15 |
| 纯峰度 | s9_2 | 10 / 11 / 10 | 10 |
| 纯 Z 3–6 阶累积量 | s9_2 | 11 / 10 / 9 | 7 |
| 行为与分布等权联合 | s9 | 13 / 13 / 12 | 12 |

初轮 VAL-A 全面板规则在行为轨道选了历史核心，VAL-D 为 12/30；在联合轨道选了 s9 等权规则，VAL-D 为 13/30。梯度与 Fisher 的 15–16/30 是事后固定配置对照，三种子固定规则相同。Copula 有限基初轮最多 4/30。累积量初轮多过一个模型，其三种子交集低于纯峰度。联合规则复用了初轮盲选的同一对组成指标，交集为 12/30。见 [三种子交集](reports/CI_SYNTHESIS/three_seed_coverage.csv)。

初轮 Gram 与 Fisher 改善都新增五个二维模型，同时失去 A2 和 A9。二维冻结样本的 Haar 机会通过比例约 0.30–0.40。四维病例的相同估计中位数约 0.0011。样本量和不同模型之间的依赖让这些数字不能直接做二项显著性检验。度量形状核查显示，梯度 Gram 和全局 Fisher 在两版合计 60 个比较中都未比单位阵更接近真实 $A^\top A$。改善可重复，并且集中在低维模型。当前数据不支持“恢复原诱导度量”的机制判断。见 [度量距离](reports/CI_B_audit/shape_distance.csv) 与 [机会基准](reports/CI_B_audit/random_gate.csv)。

## CI-E、CI-F

在相同锚点，用真的联络修正与局部 $J^\top J$ 同时处理后，每项指标仍有 10–17/30 个模型出现较低分的相对旋转。加入真的局部 polar 运输时，64 Haar 探针口径回到每项 0/30。该运输使用真坐标，是 Oracle 恒等对照。局部 Fisher 盲候选始终只输出原 V 的一个正交 R。见 [联络与运输对照](reports/CI_E_oracle/coverage.csv)。

独立数学例中，保持 $(Z,X,Y)$ 观察律相同的 45° 参数重写给出两个不相交的可恢复角度区间。严格泄漏阈值 .2 和 .3 下，每个区间的半径分别约 11.54° 和 17.46°。这一结论以允许联动修改响应核的坐标表达为条件。固定已知的主生成器是否存在同类全局对称仍未判定。[等价对照](reports/CI_F/angular_feasibility.csv)

## 复现与边界

从 Lab 17 工作树根运行。下列实验写入局部独立输出目录。复现所有 ID 需要新的 Lab 17 工作树或空白 Lab 17 输出目录，并按 common17.py 的路径提供历史冻结数据和 Lab 12 缓存。

```powershell
$lab = 'metric_lab/17_coordinate_invariant'
$fpy = 'D:/DSC15/outputs/metric_lab/15_data_supported_curvature/runtime-f/Scripts/python.exe'
python -B -m unittest discover -s "$lab/tests" -v
& $fpy -B "$lab/reproduce.py"
& $fpy -B "$lab/reproduce.py" --fresh
& $fpy -B "$lab/affine.py"
& $fpy -B "$lab/blind17.py" --wave CI_B_E
python -B "$lab/blind17.py" --wave CI_C
python -B "$lab/fusion.py"
python -B "$lab/equivalence17.py"
& $fpy -B "$lab/nonlinear17.py"
python -B "$lab/metric_audit.py"
foreach ($seed in 73,101) {
    & $fpy -B "$lab/blind17.py" --wave CI_B_E --run-id "CI_G_B_$seed" --seed $seed --search-seed $seed --methods historical gradient_metric fisher_metric local_fisher_metric
    python -B "$lab/blind17.py" --wave CI_C --run-id "CI_G_C_$seed" --seed $seed --search-seed $seed --methods kurtosis cumulant36
    python -B "$lab/fusion.py" --run-id "CI_G_D_$seed" --b-run "CI_G_B_$seed" --c-run "CI_G_C_$seed" --fixed-parent CI_D --seed $seed --search-seed $seed
}
python -B "$lab/report17.py"
```

高阶实验主要测试方向性三至六阶累积量与有限基 Copula。完整交叉累积量张量、通用 MI 或 HSIC 估计、新数据验证和正式 T1 仍未运行。归档和正交校验见 [verification](reports/VERIFICATION.json)。
