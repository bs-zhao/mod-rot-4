# Lab 18-P — Paired-Observation Hessian Rotation
## 只在真实配对的 Z、X 上求导：最终简单性指标收束实验

**2026-12-16；执行协议，尚未实现或运行。** 这是一个小型、独立、有限预算的实验，不是新的大规模指标研发计划。直接复用已有冻结 Decoder、导数缓存逻辑、指标与旋转优化器。优先回答：只在真实发生过的被试—试次配对上计算 Hessian Energy，能否得到一个足够简洁、通用、近似恢复良好的固定指标？优先全部30个模型，其次全部15个连续响应 L 模型。原严格 T0/T1 不变；新增近似恢复目标是独立、明确标注的实用目标，不能冒称达到 T0。

## 1. 背景和已有证据

- [Lab12](../12_functional_structure/README.md) 的主 pilot 是64个真实TRAIN Z ×32个真实X行的笛卡尔积（固定题库可用全bank）；两个边际都真实，但不一定是实际配对。其历史指标中存在真参数坐标下 Oracle 30/30 的候选。
- [Lab13](../13_sobol_rotation/README_RESULTS.md) 的有限差分以真实锚点为中心构造扰动；更大步长及观测校正没有解决恢复问题。
- Lab15 的真实点云、同支持 AD 与普通 AD 在UX对照下均为TRAIN 7/30、VAL-D 6/30；不能据此断言所有真实配对积分与笛卡尔积等价。
- [Lab14 结果](https://github.com/bs-zhao/mod-rot-4/blob/lab14-direct-matrix/metric_lab/14_direct_matrix_rotation/README_RESULTS.md)：用实际配对 ZXY 拟合三次响应面，DMG03 固定融合三种子均22/30；去掉法向曲率的 FC[UX.RWGL|UU.GL.S0.03]+0.3ZI 在七组训练被试重估中每次20–21/30，19个模型全过。DMG03 seed31按 MCC≥.80、leak_max≤.40 为26/30、L为13/15，尚非独立验证。
- Lab16/17 用户交接：30/30 存在满足原门槛的正交旋转；非轴对齐混合可破坏指标。两分支如未推送，从本机只读核查；不假定其源码可从main访问。不要把配对求导描述为已经解决坐标弯曲。
- 本实验的区别是严格的 empirical JOINT measure：对冻结 Decoder 只在真实试次配对求导；不是用 Y 回归、不是对真实点云拟合 Hessian、不是扩大差分步长。先审计历史代码，若存在完全相同的缓存与估计目标，直接验证复用，勿重复计算。

## 2. 冻结面板、独立性、输入和坐标

30模型 = C1 C2 C3 CR3 CR4 CR5 A1 A2 A3 A6 A7 A8 A9 A10 A11 及其对应15个 L 版本。禁止修改模型、生成数据、响应噪声、T分布、NP、checkpoint、beta、latent_dim、S7 gate、Z、splits、原评价标准。不能为单个模型写专属指标或挑最佳 R。L 子面板作为预先声明的次级科研目标，仍报告全部30。
只新建本目录 metric_lab/18_paired_observation_hessian/ 及 outputs/metric_lab/18_paired_observation_hessian/。独立 worktree 与实验分支 lab18-paired-observation-hessian（若已有其他 Lab18 路线，保留它，不覆盖；可用独立分支名）。先 git worktree list，核查资源；旧lab、原数据和环境只读。不切换旧工作树，不停旧进程，不清理历史输出。默认 CPU 1–2 workers、BLAS1；仅确认GPU空闲时用独立串行任务。
先读取：
- ../12_functional_structure/io_adapter.py、run.py、oracle_surface.py、指标和张量缓存模块；
- ../07_unified_benchmark/wave4_2/surfaces.py；
- ../08_wave4_2_second_wave/wave2/blind_inputs.py、evaluate_recovery.py、optimizers.py；
- Lab12 README、Lab13 README_RESULTS、Lab14 固定指标实现、Lab15 配对/支持诊断；若本地可读，Lab16/17的Oracle八项指标清单。
原12 payload: outputs/metric_lab/08_wave4_2_second_wave/W2r1/blind_payload/<toy>.npz；A18: outputs/metric_lab/11_a_series_w4/A18r1/payload/<toy>.npz；eval_only 独立；A18冻结选择 outputs/a_series_stage_a/selected_runs.json。实际文件路径以已冻结 manifest 为准，记录 SHA256。缺payload按既有只读导出流程，不重训，不生成替代数据。
验证 subject IDs、trial IDs、Z、X、Y、split、scaler、响应通道、checkpoint哈希与历史一致。X必须为每个实际trial完整行，不能逐列独立抽样；同一被试所有trial共享冻结Z。固定题库只有经逐被试真实行核验后才视为完整共同bank。原VAL按被试划分为VAL-A和VAL-D（若已有固定拆分则复用）；TRAIN拟合/搜索、VAL-A盲选择、VAL-D盲复评、TEST只锁后评价。冻结全context Z 的内生性如实说明，不称新trial独立泛化。
行向量 U=V@R.T，列向量 u=Rv；s9 V=Z，s9_2 V=(Z-mean_all)/sd_all (ddof=0)，历史边际标准化，不是whitening。R严格正交，Frobenius误差<1e-8。两frame都测试，同一固定配置含frame，不允许每toy挑frame。s9_2 的求导通过正确链式映射回V；X单位和输出单位沿用历史接口，不任意改变。

## 3. 核心实验：真实配对测度（唯一主创新）

定义冻结 Decoder g(v,x)。binary 使用历史 logit difference，L 使用原连续响应单位。概率通道可作为一个明确标记的敏感性对照，但不与logit混用。
对TRAIN被试 s 的真实试次 t：
    a_st = ∇_v g(v_s,x_st)
    H_st = ∇²_vv g(v_s,x_st)
    B_st = ∇²_vx g(v_s,x_st)   （仅历史接口允许的连续刺激方向）
主估计：
    E_UU,ij(R) = (1/S) Σ_s (1/n_s) Σ_t [(R H_st Rᵀ)_ij]²
    E_UX,ij(R) = (1/S) Σ_s (1/n_s) Σ_t [(R B_st)_ij]²
    E_G,i(R)   = (1/S) Σ_s (1/n_s) Σ_t [(R a_st)_i]²
每名被试等权，被试内每个实际试次等权。若每人随机抽取固定数真实trial，使用该被试抽样均值作为全trial均值的估计；不同被试数不等时仍按被试等权，记录选中IDs。若无有效UX方向/部分mask，记录覆盖和真实权重，分块合法归一，不能悄悄补零或把无定义当稀疏。
**主线每一次 Decoder 调用必须可追溯至实际 (sid,tid)，即 V=真实该被试Z、X=该trial真实完整行。** 禁止 Z-X重组、随机高斯/均匀Z、人工X、插值、反事实、有限差分扰动、平滑、重训或代理函数。AD在实际点的无穷小导数并不等同于从实际邻近点估计导数；本实验只改积分测度，不声称修复导数本身。对UX，若X离散、方向不可微或历史合法域不允许该偏导，则禁止把形式导数称真实刺激效应；主UU/G仍用全真实行。可用同一被试真实trial的梯度变化构造另标GXcontrast，不生成反事实X。
实际配对是主科学对象。对固定完整共同bank且同等权、无缺失，真实配对的全量积分与相同被试×完整bank笛卡尔积分数学上相等；这种模型的差异只能来自抽样、权重或数值错误，不能宣传为新机制。

## 4. 缓存：只求导一次，所有 R 精确复用

对每个点保留 signed H（或只累计外积），h_st=vec(H_st)，
    K_UU = Σ_st w_st h_st h_stᵀ
    E_UU(R) = diag[(R⊗R) K_UU (R⊗R)ᵀ]
按代码vec顺序验收。UX 每列缓存 Σ w b_j b_jᵀ；G 缓存 Σ w a aᵀ。对称H的完整Frobenius能量与上三角去重版本按原metric定义分别处理，不混用。不能直接旋转已经平方、平均的能量矩阵。使用torch.func/vmap或历史导数接口，float64累计，必要时分chunk，冻结NP只读。s9_2链式变换 H→D H D，B→D B，a→D a，D=diag(sd_all)；验证与直接在新frame求导一致。
采样IDs、权重、mask、缓存对所有R固定。梯度和二阶张量的trace不变量、任意R直接AD vs contraction在小测试上相等。不要为每个旋转重新跑NN；GPU只用于缓存，CPU做全部搜索。每块记录有效被试数、trial数、覆盖率、能量、top1%能量占比、NaN、近零块。

## 5. 受控对照：仅改变积分测度

P（主线）真实配对：每被试抽相同预算的实际trial。
C（历史笛卡尔）真实V×真实完整X行：固定相同被试集合、匹配trial/导数评估预算、X边际抽样规则尽量一致；不将此对照冒称实际配对。
S（可选、低成本）对同一 P 样本在被试之间打乱整行X，保留Z及X边际和样本数但破坏配对；严格固定随机种子，仅作诊断。不能打乱X列或改变真实数据文件。
P与C使用同一Decoder、frame、channel、metric、合法mask规则、候选R和搜索预算。报告 joint vs product 的分布差异、缓存相对差、目标曲线rank相关、最优R距离、恢复差。比较UX共同合法支持与全覆盖两种结果。固定bank完整等权一致性是强制验收；随机设计X独立于Z时，P和C总体估计目标应接近但有限样本不同；不能预设P必然更好。
独立VAL-D重新抽真实配对估计矩，并按同一个blind loss对TRAIN候选重排；P的VAL-D同样不允许重组X。C按对应C测度复评。

## 6. 只测试少量可解释的固定指标

先准确读取旧实现，不凭名称重写公式，不再扩展数百/数千个指标。候选注册表存精确源码位置、公式、参数、权重、frame和估计目标。使用历史 rational soft-L0：
    q_i = e_i / Σ e_i
    S_c(e) = mean_i [ q_i/(q_i+c/n) ], c=.03（n为元素数）
上式是常用版本，历史八项指标/FC/ZI的具体归一与mask以源码为准；不得把不同版本混称。零能量时记录flat/undefined；融合中按预注册历史zero-block规则，不靠压零作弊。
主候选：
M1 **纯 UU Hessian Energy sparsity**（优先展示）：最小化完整二阶能量块的soft-L0；对照 c=.01,.03；另列自项/交互项，不把offdiag-only当普适原则。linear模型可能H≈0，不识别方向。
M2 **UX functional sparsity**：历史 RWGL=.75 energy-weighted row +.25 global；若没有合法UX，按既有规则使用G/真实刺激梯度对比作为另命名候选，不能无声替换。
M3 **UX+UU**：复用 Lab12/14 历史 FC[UX.RWGL|UU.GL.S0.03] 的准确权重和Haar校准；另一个历史SL0.UXUU核心控制（从源码核对）。
M4 **UX+UU+ZI**：M3+0.3·ZI，复用Lab14原边际熵和/独立性估计及原尺度。若换了FC/ZI实现则另命名。仅从真实TRAIN V估ZI，统一规则。
M5 **历史8项Oracle指标**：从Lab16/17或Lab12冻结registry读准确ID；凡能由现有G/UX/UU缓存构造的全部纳入，并去重。若需要更高阶导数，只列未运行，除非恰是最有希望的一个且预算允许；不为了复现8项而扩大主实验。
可选一个 curvature-adaptive M3 版本：历史 w=E_UU/(E_UU+s E_G)，s取已登记的固定值，使用相同尺度规范，压低近零曲率影响。不得使用T选每个模型的w。
参考：identity、固定Haar随机旋转（至少512，k2可密角度）、Lab14既有最佳固定回归指标（完整名称、seed及其历史结果，若缓存可用则重新算连续质量；不需要本lab再拟合代理）。候选总量目标≤20个不同数学公式/固定参数组合（frame/测度不计入），不再搜索ZI/soft-L0的大网格。不得在盲搜索中读T、真实函数、监督R、历史逐模型结果或用旧R初始化。

## 7. 恢复评价：近似正确是新增目标，不降低旧标准

锁后读取 TEST T，使用历史Hungarian匹配 |Corr(U,T)|，保存 signed UT、匹配后绝对UT及R。每个模型：
- MCC = matched |r| 平均；MCC_min = 最弱匹配 |r|；
- leak_max = 最大非匹配 |r|，leak_mean / leak_RMS；
- margin_i = |C_ii| - max(max_{j≠i}|C_ij|, max_{j≠i}|C_ji|)，同时考虑行和列；margin_mean、margin_min；
- 监督差距 MCC_sup-MCC；与随机R分布比较（同样匹配规则，保存percentile；随机只是描述性基准，不保证显著性）。
**旧 strict pass**：MCC≥同frame监督MCC−.05 且 leak_max<.2（C1 C2 C3 A2 A6 A9及其L）或<.3（其余）；T0/T1照原协议。
**新增 practical pass（预注册）**：MCC≥.80、leak_max≤.40、margin_min>0。目标30/30，若不能则同一固定配置在全部15个L上15/15；额外报告MCC_min≥.70覆盖、平均MCC≥.90、最差margin、leak_RMS。不要只报平均值；不要将缺失/无定义剔除分母。旧Lab14 26/30、L13/15是前两条阈值的事后重算，未验证第三条，所以不可直接叫本新标准的通过数。
**连续排名**：先比较实用覆盖率，再比较最差模型的margin_min和MCC_min，再比较跨模型margin_mean；并列优先成分少、无额外参数的指标。补充连续score Q=MCC−leak_max 与 Q_min=margin_min，报告mean/median/min。所有toy等权，L组与30组分别排名；必须给出所有模型结果，即便只实现L实用目标。可以把历史最优指标当development候选，但真值排名只能用于锁后统一选一个配置；不是部署时的loss，更不是每个toy选自己最好的R。
已反复看过这些toy，任何在该面板选择的指标都是development。新seed和重新抽TRAIN被试验证稳定性而非新模型泛化。真实研究不可能用T决定采用哪个配置。

## 8. 紧凑 Pipeline、预算与停止条件

POH00 验收与审计：
- 查历史是否已经在完整实际配对上计算同样的AD缓存。完全相同可复用，否则实际实现；写 audit_overlap.csv。
- 测试 quadratic H精确、linear UU=0、a*b 的45°反例、frame链式、缓存旋转、固定bank P=C、随机/不等trial数被试等权、真实trial追踪（主线任何伪造点拒绝）、blind T访问拒绝、锁后篡改拒绝。至少C1/CR3/A3/A7及其L版 smoke；只查工程，不按恢复结果调模型。所有30冻结payload核验。

POH01 初筛（全30优先，不只挑容易的L）：
- seed31；每模型128个TRAIN被试×每人32个实际trial（不放回，若不足取全部），与C等预算；两frame从同raw缓存变换。固定相同锚点和X随机种子用于所有指标；float64累计。验证在代表性8个模型的较大预算稳定性，不用T决定积分预算。
- cache→预注册指标（≤20）→共享候选库→盲搜索→锁→评价。k2 dense grid 901个角度+refine，k≥3复用历史Haar/Givens S0（实际参数从源码读）；优先便宜缓存搜索。VAL-D按同样规模独立被试复评。只按固定规则输出一个R，不按T从候选中选。
- 把所有30×指标×frame×measure的结果完整落盘，历史T0及实用标准并列。先看P能否超过C，以及是否已有足够好的单一指标。不得将更好恢复归因于P，除非同配置配对对照支持。

POH02 收束：
- 固定全30冠军和L冠军（可相同）、最简单的M1/M3及Lab14强baseline，合计最多3个新候选加一个历史对照；按POH01连续排名和可解释性一次性选定，记录post-lock development selection。
- 种子73、101，抽不同TRAIN被试和trial，提升到512被试×64trial（资源允许；固定bank可全bank敏感性）。至少两组互斥TRAIN子样本，VAL-D使用不同被试；同一配置不要重新调参。固定候选全30都跑；若资源受限可先L15，明确剩余未完成项。每个seed独立锁定，不选best seed。
- 报告各seed和三次共同通过、最差seed的连续指标、逐模型UT热图、随机对照及原strict标准。尽量用冻结回归指标的历史完整UT/矩阵复评，不能把不同预算当同条件比较。
- 若实用30/30或L15/15稳定，停止开发，冻结可复现指标、frame、采样规则及盲R输出；若旧T0同时达成，原T1另外触发。若还剩少数失败，只允许一轮小消融（M1 vs M3 vs M4、P vs C、c=.01/.03），不新增曲率估计器、非线性运输或大规模权重扫参。仍失败则交付最好的固定规则与真实失败矩阵，不放宽阈值、不拼接各toy最优值、不继续无止境实验。科学结论区分“实用近似恢复”“严格恢复”“普适数学可识别性”。

## 9. 工程输出与逐波自动保存

建议新增 run.py、run_all.py、paired_cache.py、metrics_adapter.py、report.py、tests/；复用历史通用模块，只读，不修改它们。CLI待实现：
    python metric_lab/18_paired_observation_hessian/run_all.py --run-id POH00 --phase acceptance --jobs 2
    python metric_lab/18_paired_observation_hessian/run_all.py --run-id POH01 --phase all --measures paired cartesian --frames s9 s9_2 --subjects 128 --trials 32 --seed 31 --jobs 2
    python metric_lab/18_paired_observation_hessian/run_all.py --run-id POH02 --phase all --shortlist-from POH01 --subjects 512 --trials 64 --seeds 73 101 --jobs 2
支持 --model、--resume、--source-root、--output-root、--device、--chunk、--phase blind/lock/evaluate/archive/all；不声称脚本已实现。每个job原子保存，失败记录保留。blind只接触TRAIN/允许VAL真实观测与冻结decoder最小权重，不能读取T/R*/oracle；评价独立进程，只读盲锁。
每波输出 outputs/metric_lab/18_paired_observation_hessian/<run-id>/{manifest,registry,jobs,cache,blind,locks,results,figures,logs,archive}/：
- source_manifest.json、candidate_registry.csv、expected_jobs.csv、audit_overlap.csv、acceptance.csv；
- sampled_actual_trial_ids/weights、support_and_energy.csv、cache_hashes.json、R矩阵与目标值、候选锁 SHA256；
- per_model_recovery.csv（上述全部连续指标和strict/practical）、fixed_coverage.csv（30和L15）、paired_vs_cartesian.csv、seed_robustness.csv、random_baseline.csv、failure_diagnostics.csv；
- 全部30模型每个最终候选的匹配后UT热图，单独L15大图、最差模型单图、paired vs cartesian并排图、MCC与leak散点。图统一色标，保留signed和absolute数值，不能只画通过模型；
- wave_index.jsonl、<run-id>_key.zip（含小结果、锁、图、配置、版本、错误；大缓存保存路径和hash），验证ZIP和R正交误差。
每波结束/中断先保存验证、更新本目录 EXPERIMENT_LOG.md 与 README_RESULTS.md，提交推送到独立实验分支，再开展下一波。不要提交原始数据、checkpoint或大型私有缓存，不自动merge main或force push。若权限/资源不足，保存本地可resume状态、报告具体障碍。
最终只需交付一个最简固定指标（另报L子面板冠军若不同）、完整公式和实际实现、30/15连续指标及strict/practical覆盖、复现命令、最终R NPZ（U=V@R.T）、UT图、限制。不要把本协议当作已完成实验。

## 10. Agent启动语

请从零负责 Lab18-P — Paired-Observation Hessian Rotation。完整阅读本README，先审计Lab12–17是否已有完全相同的真实配对AD估计；没有则独立实现。主路线只在真实被试的实际trial配对 (Z_s,X_st) 上计算冻结Decoder的 G、UU、合法UX，先按被试等权累计signed导数外积，再精确旋转能量。不得重组Z/X、造点、平滑、重训或拟合代理。笛卡尔积只作同预算对照。优先纯UU、UX、UX+UU、UX+UU+ZI及历史成功指标，不新开大规模指标搜索。全部30模型、两frame、先盲搜再hash锁后读T；以完整UT矩阵、MCC、leak及margin同时评估原strict与新practical目标。争取一个固定指标30/30近似恢复，若不行争取同一指标L15/15；不降低原T0/T1，不为单模型挑规则。优先复用已有缓存和结果，首轮后只确认最多3个候选，三种子/分被试复跑，按停止规则快速收束。每波自动保存、ZIP、日志、结果README及独立分支push。绝不干扰其他实验。请实际运行而非仅写代码，并诚实交付失败。
