# Lab 16 首阶段结果

## 正交可行性

在固定的 30 个模型中，s9 与 s9_2 各有 30/30 个模型存在正交矩阵，可同时满足 `MCC ≥ 冻结监督 MCC − 0.05` 和原有严格 leakage 门槛。直接检验历史监督 Rstar，两版也各有 30/30 通过。只用 TRAIN T 优化的 60 个候选先完成哈希锁定，再分别原样应用于 VAL 和 TEST。两个评估拆分均为 60/60 通过。TEST oracle 的结论是这个冻结样本上的可行性。TRAIN 锁后复评另外说明这些见证不依赖对 TEST 噪声的适配。

两版 TRAIN→TEST 见证中，最小 MCC 裕度分别为 0.04976 和 0.04997，最小 leakage 裕度分别为 0.07898 和 0.13607。O03 对每个见证给出局部角度保护界，并验证了所有 60 个模型×坐标案例均至少存在一个 10° 单平面扰动仍然通过。原恢复规则在此面板允许一个旋转邻域，具体大小受条件数与匹配间隔影响。见 [O01 总计](reports/ORTHO01/summary.csv)、[TRAIN 锁后结果](reports/ORTHO01/train_oracle_replay.csv) 与 [角度扰动](reports/O03/angular_stability.csv)。

## 历史 Oracle 指标的信息损失

按各历史波次自身输出核对，Lab 12 W5pilot 有 35 项局部 Perfect 30/30 的指标，两版全局实用各 6 项。W5col 有 38 项局部 Perfect，两版全局实用分别有 8 项和 9 项，其中 8 项共同通过。局部格点判定、有限预算全局搜索、冻结 Decoder 上的盲恢复是三个不同观测量。

对这 8 项共同通过指标，在 W5col 真参数缓存的匹配 Haar 库中，每项均有 0/30 个模型出现低于真实轴的探针。换到冻结 Decoder 的历史缓存后，各指标有 16–20 个模型出现低于监督轴的探针。单独使用二阶 self 项时，冻结 Decoder 上的对应数字为 27–28 个模型。O02 对已存档面板重评分，Oracle 与 Decoder 缓存的原始采样差异保留。见 [历史计数](reports/O02r1/legacy_summary.csv) 与 [同扰动库及组分消融](reports/O02r1/paired_summary.csv)。

O04 在同一批实际刺激和真实 T 锚点上消除上述采样差异，将原目标沿拟合坐标 Jacobian 拉回。原生真 T 仍为每项 0/30。各指标出现更低分 Haar 探针的模型数，仿射 Jacobian 为 8–9/30，三次 Jacobian 为 10–16/30，加入三次映射 Hessian 后为 10–17/30，冻结 Decoder 为 17–20/30。仿射斜切与非等距尺度已经足以改变部分目标的轴偏好。加入坐标二阶项对不同指标的效应不具单调性。冻结 Decoder 分臂还包含条件平均、近似与运行点差异。该实验只用 s9、固定小面板，并且以 128 个 Haar 探针作为统一诊断预算。见 [同点拉回结果](reports/O04/pullback_summary.csv)。

## 纯潜变量峰度的重复性

REF00 的 10/30 在两版坐标中均由三维的 2/6 和四维的 8/16 构成，二维为 0/6，六维为 0/2。O05 将 TRAIN 被试拆成三个互斥子集，复用峰度目标与原搜索。冻结 TEST 上，s9 各子集为 9/30、8/30、10/30，三次交集为 8/30；s9_2 为 9/30、10/30、10/30，交集为 9/30。子集间旋转的符号排列等价距离中位数约 0.083。数据支持该分布信号对部分模型可重复，三个重分样仍复用了同一个 TEST 样本和同一批冻结全上下文 Z。见 [潜维度分层](reports/O02r1/latent_only_by_dimension.csv) 与 [重分样复评](reports/O05/summary.csv)。

## 已知生成器下的局部信息

O06 使用每个被试的实际刺激，在 30 个模型的 TRAIN、VAL 各抽 24 人，每人 64 条。在采用的相对奇异值 1e-6 口径下，1,440 个被试设计的真实 logit Jacobian 与 Fisher 加权 Jacobian 均为数值满秩。更严格的 1e-2 口径下，Fisher 加权 Jacobian 在 TRAIN 为 718/720、VAL 为 704/720。这里的量是指定生成器和语义坐标下的局部参数信息。它不提供全局逆映射，也不从未知生成器的观测分布中自动给出参数轴的语义。见 [局部信息分层](reports/O06/summary.csv)。

当生成器和潜变量分布允许联动重参数化时，任意合法可逆变换可以重写条件响应核与参数分布，使积分后的观测分布相同。若 Z 是观测上下文的固定编码，两种重写下的 Z 分布也相同。指定原生成器和刺激坐标可以缩小这种等价类。对固定模型族的全局参数化唯一性及可盲识别的附加条件仍待研究。

## 复现

从工作树根目录运行。

```powershell
$lab = 'metric_lab/16_orthogonal_recovery'
$fpy = 'D:/DSC15/outputs/metric_lab/15_data_supported_curvature/runtime-f/Scripts/python.exe'
python -B -m unittest discover -s "$lab/tests" -v
python -B "$lab/run.py"
& $fpy -B "$lab/evidence.py" --run-id O02r1
python -B "$lab/ambiguity.py"
& $fpy -B "$lab/pullback.py"
python -B "$lab/kurtosis_only.py"
& $fpy -B "$lab/local_information.py"
```

以上为实际使用的运行 ID。复现需使用干净的实验输出路径，保留已有 ZIP。O02 初次启动停在依赖加载，存档的 O02r1 复用了 Lab 15 的独立 CPU PyTorch 环境，未安装或改动共享依赖。六个归档的校验见 [归档清单](reports/VERIFICATION.json)。
