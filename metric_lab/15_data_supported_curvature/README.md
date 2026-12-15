# Lab 15 — Data-Supported Curvature (DSC)
## 数据支持尺度的曲率恢复、直接弱形式二阶统计与坐标弯曲鲁棒旋转

**2026-12-15；执行协议，尚未实现或运行。** 本 README 与 [详细实验计划](EXPERIMENT_PLAN.md) 构成给一个从未接触项目的 AI coding/research agent 的完整任务书。目标是在冻结的30模型面板找到一个固定盲正交旋转算法；不保证该算法数学上必然存在。不能只开发代码或跑一次 pilot 后停止；须验收、执行、锁定、评价、归档、诊断、迭代。Lab13、Lab14 均独立，不能干扰它们或等待其新结果。

## 0. 背景及新研究的必要性
每个被试 s 有真实认知参数 T_s（只在锁后评价可见），真实刺激 X_st、binary choice 或 noisy continuous logit Y_st。冻结 Neural Process (NP) 提取 Z_s；Stage A 已完成。Stage B 寻找 U=RV, R∈O(k)，让坐标轴恢复真实认知参数（允许符号和排列），不改变 Z。
- [Lab12](../12_functional_structure/README.md)：W5 Hessian/结构指标最佳固定18/30，事后并集26/30；35个指标30/30 Oracle 局部 Perfect，7个30/30 Oracle practical。局部成功不是全局成功。
- [Lab13](../13_sobol_rotation/README.md) 与 [阶段报告](../13_sobol_rotation/README_RESULTS.md)：W6A最佳14/30；W6C固定步长.5/1/1.5 SD及平均的288配置，最佳16/30，另两种子17、18，三种子共同通过15；仿射真函数桥接28/30。
- W6D截至2026-12-13已完成。以仿射桥接为参考，18个有曲率模型的错位中位数：原Decoder .55、用无噪期望拟合校正 .56、三次坐标桥接 .56、实际Y校正 .60。三种子共同通过原/校正Decoder均14/30。支持坐标弯曲假说，而非证明所有误差皆由弯曲造成；所谓“无限数据校正”是有限无噪试次加限定多项式，不是非参数总体真值。不要再把普通增加样本、固定h或同种校正称新研究。
- [Lab14](../14_direct_matrix_rotation/README.md) 完全禁止Decoder/checkpoint，利用 ZXY 矩阵/被试行为特征/统计回归；DM-A已有高阶矩、DM-D规划局部二次回归、DM-E规划预测复杂度。Lab15的不同目标是**在数据支持的尺度辨识二阶结构，并特别研究不恢复逐点Hessian就估计其积分结构**。先审计是否重复，复用经过验收的纯数值实现而不等待旧lab运行。

科学问题：H1 高频近似误差在数据支持的尺度可被过滤；H2 预测等价的最小粗糙度函数有更可重复的结构；H3 坐标弯曲使原轴不再具有简单普通Hessian，可通过响应流形几何减弱部分影响；H4 直接积分/弱形式二阶矩足以识别方向，绕过Decoder和逐点Hessian；H5 某些模型即使曲率准确也没有唯一原轴。逐项证伪，不预设H1-H4成立。

## 1. 路线与信息权限（互相独立）
D（Direct）：核心主线之一。只读冻结Z、实际X/Y、subject/trial IDs、split、观测类型及真实bank。**不允许加载NP checkpoint、Decoder、预测p/logit、代理网络或其派生缓存。** 直接估计加权平均Hessian、Stein矩、弱形式矩及其有限基能量；不必逐点求导，不必拟合完整响应函数。可拟合Z密度/score、X设计密度、盲nuisance，另标需要响应回归的扩展。D单独全30盲搜/确认，失败不影响F/P。
F（Frozen）：只读冻结Decoder；用真实Z/X/Y限定支持尺度、误差核验。不得更新原网络。
P（Proxy）：固定Z、独立新建光滑代理；P1拟合冻结Decoder；P2只用TRAIN真实Y；P3混合或残差校正并受预测约束。绝不覆盖NP。
EVAL：真实T、f、监督R*、oracle/bridge仅在盲锁定后独立评价。各轨道分进程和白名单；D不能借F/P结果作选择、初始化或尺度调参。允许事后在同目标测度比较，不可把混合算法冒称decoder-free。跨轨道融合另标 FP 或 FDP；先报告单轨道。

## 2. 不可修改的面板、坐标、成功标准
固定30：C1 C2 C3 CR3 CR4 CR5 C1L C2L C3L CR3L CR4L CR5L；A1 A2 A3 A6 A7 A8 A9 A10 A11 A1L A2L A3L A6L A7L A8L A9L A10L A11L。A4/A4L已上游排除，A5/A5L不在冻结A18。禁止修改生成器、T范围/分布、X设计、试次、噪声、已有数据/split、NP训练、beta、latent dim、Stage A gate、checkpoint、Z、历史scaler、恢复阈值。不得按toy名称、公式、T或已有恢复结果给单模型选择方法。允许同一预定义规则根据盲样本量、响应类型、支持情况、实际bank判断自适应。
列向量 U=RV，行矩阵 U=V@R.T。s9 V=Z；s9_2 V=(Z-mean_all)/sd_all，ddof=0，历史边际标准化，不是whitening。内部数值预处理必须回转系数到原frame，最后R严格正交 Frobenius误差<1e-8。禁止scale/shear/nonlinear map、降维或换Z。诊断不改变主U。
TEST T与U相关矩阵做绝对相关Hungarian matching。保持旧规则：
- MCC >= supervised_MCC - .05；且 leak_max < .2（C1 C2 C3 A2 A6 A9及其L版）或 < .3（其余）。
- 使用同frame冻结监督参考。严格小于不四舍五入，报告MCC_min、signed/absolute UT、泄漏、监督gap及signed-permutation distance。补充统一.2/.3不替代主标准。
- T0：同一固定配置30/30。T1：30×3估计种子31/73/101×3搜索种子31/73/101=270/270；独立盲D-validation复评选出的最终唯一部署R亦30/30（这里D-validation不是轨道D）。种子若不改变确定性估计器，不能把重复当独立证据；另报被试分割/cluster bootstrap。T2独立新数据/模型族是未来研究，不生成新主面板。
- NA/flat/error/未运行仍计入30分母；per-model best/事后并集仅诊断。反复利用本面板恢复标签开发统一配置仍是development，不是独立泛化。

## 3. 数据、源码、真值隔离
先实际读取以下文件核对接口、代码和hash，不凭旧README猜：
../08_wave4_2_second_wave/wave2/blind_inputs.py、evaluate_recovery.py、optimizers.py；
../12_functional_structure/io_adapter.py、oracle_surface.py、run.py；
../07_unified_benchmark/wave4_2/surfaces.py；
../03_s9_metric_curves/s9curves/sources.py；
Lab13 W6C/W6D报告及源码、Lab14协议/当前可用源码。
原12：outputs/metric_lab/08_wave4_2_second_wave/W2r1/blind_payload/<toy>.npz 与 eval_only/<toy>.npz。
新增18：outputs/metric_lab/11_a_series_w4/A18r1/payload/<toy>.npz 与 eval_only/<toy>.npz；冻结选择 outputs/a_series_stage_a/selected_runs.json。
白名单 Z[N,k], X[M,p], Y[M], sid[M], tid(optional), counts, starts, train/val/test IDs, response_kind, 实际bank(optional), 必要scaler/provenance；F/P1/P3额外允许冻结Decoder所需权重与结构元数据。验证S1/S5/checkpoint/payload/splits SHA256、顺序、frame、finite、binary∈{0,1}、L为实际带噪响应非oracle；实际逐被试对齐后才认固定bank。随机X保留完整真实行。缺文件按旧冻结选择导出，不重训；报具体路径及原因。
TRAIN拟合；原VAL按被试固定拆VAL-A（选择盲估计器）和VAL-D（独立复评），不足时预注册TRAIN cross-fit + 原VAL复评；不挪TEST。盲输入不含TEST Y/X；全体Z只供历史frame scaler/锁后应用；估计/搜索仅TRAIN和允许VAL。D轨道物理独立payload，不含checkpoint路径、预测、T等。F只允许必要网络字段；若旧loader触及T，在隔离prepare导出最小state_dict。禁止盲进程读模型公式、旧R/recovery、oracle cache、T/R*。调度ID不进入指标。用独立进程、allowlist、I/O audit hook及主动越界测试防意外泄漏（非OS安全沙箱）。
关键限制：Z已用全context提取，真实Y可能参与Z学习；按被试划分不等于新trial独立。split-half/cross-fit可降低估计噪声但不能消除Z-Y内生性，标conditional-on-frozen-Z；不重算主Z，不声称独立新trial预测。

## 4. 共用数学设施
目标m(v,x)=E[Y|V=v,X=x]（binary概率或连续logit均值），f_D为冻结Decoder函数，二者不同；logit(m)≠E[真实eta|V,X]。分别报告p和eta，连续用原单位。binary的Y不能直接估计logit；直接弱形式主线只能估计p，另设有回归nuisance的logit扩展并说明边界。
保留G=grad_V f、UU=H_VV、UX=H_VX、条件X基、GM/GC等。p=sigmoid(eta)，H_p=p'(eta)H_eta+p''(eta)grad eta grad eta^T，混合H同理。离散X使用刺激对比，不伪称连续导数。
参考测度：J_actual按被试等权、每trial 1/count_s；J_common为固定TRAIN V锚点×实际X完整行/固定bank，并经联合支持诊断。随机X笛卡尔积不是实际观测，支持不足要报告排除质量。D弱形式另定义连续目标密度r或离散bank参考，每个estimand单列，匹配时才比较。
所有R共享固定原frame锚点、邻居、mask、权重、尺度、随机数和X参考；先估计再旋转。G_U=RG_V，H_UU=R H R^T，H_UX=R H_VX。局部Σ(v)的平滑只计算位置固定kernel的导数，不对Σ(v)再求导。内部标准化须链式转换。有限差分/平滑/弱形式系数不是同一个逐点无穷小Hessian。
中心二阶差分误差在一致函数误差≤epsilon且真实四阶导数≤M时≤4epsilon/h²+Mh²/12；平均NLL不提供uniform epsilon。Hessian误差可能过大或过小；有限样本能支持多个同预测不同导数的函数。报告偏差、方差、估计目标改变。
能量先缓存signed h_c=vec(derivative block)及C_c=E[h_c h_c^T]，旋转后能量diag(K C K^T), K为相应Kronecker变换；不能旋转已平方矩阵。均值会正负抵消。cross-fit sym(h_A h_B^T)在独立同目标近无偏条件下减少平方噪声偏差；保留负值，PSD shrink作为单独敏感性分析。按被试cluster bootstrap，不把数百万trial当独立Z。权重必须在R前由旋转不变的整块误差/支持指标确定，等权与可靠性权重并报、明确改变estimand。

## 5. 波次及优先顺序（具体方法见 EXPERIMENT_PLAN.md）
DSC-00：历史审计、数据冻结、防火墙、数学和数值验收，复现少量W6C/AD关键控制。
**DSC-A：Direct Weak/Stein Hessian（优先级最高，与B并行）**。不加载Decoder。从真实ZXY直接构造加权平均二阶矩。Gaussian pHd为基准，非高斯score、compact weak form、条件X与多测试函数、正交基/Gram能量、cross-fitting；对全部30模型盲搜。必须包含不拟合响应函数的版本，禁止仅用全局signed平均就结束。直接估计UX及G的弱形式/刺激对比作为扩展，严格检查条件。
DSC-B：支持与分辨率。多维局部几何、联合(z,x)覆盖、独立被试ESS、二次设计矩阵秩/方向覆盖、微分权重误差放大；盲选择带宽。不把平均KNN距离当通用h。
DSC-C：冻结Decoder在真实点云上的meshless微分、局部二次与SmoothHess；数据支持的多尺度有限差分；同支持匹配对照，不重新训练NP。
DSC-D：预测等价约束下最小粗糙度代理。固定Z，独立fit，比较二阶/三阶/四阶和高频惩罚；盲VAL-A非劣效约束，找到最光滑可行模型而非随意降低NLL要求。
DSC-E：坐标弯曲鲁棒几何。把不同X下的响应构成向量F(v)，估计切空间、法向Hessian、梯度metric及混合导数。法向投影可消除光滑重参数化的纯坐标二阶弯曲项，但不消除Jacobian混合；检验而非保证。
DSC-F：识别强度、统一指标及轨道内融合。弱矩联合对角化、非对角/自项/混合结构、Hessian能量、局部目标曲率与扰动稳定性；G/UX/UU/normal与多尺度共识消融。D单独候选永不借F/P。跨轨道混合另报。
DSC-CONFIRM：固定算法T0后立即锁定并T1确认，不按真值挑seed。未成功按证据开发下波。
四条核心假设（A/C/D/E）必须分别实跑；不允许把A降级为附录、或因C/D失败取消A。优先A的低成本全30矩估计和B的支持诊断；C与D可随后独立，E先在小面板验证数学，再全30。每波预注册候选和计算预算；新方法须有不同数学依据而非无穷扫Soft-L0。

## 6. 搜索与公平比较
共享每frame的盲Haar/Givens候选库，R前一次估计缓存。历史S0/S1预算照原优化器，先核实数值（S0通常k≤4 400/8、k6 2000/30；S1 2000/40、10000/150）。k2 dense grid；k≥3 Haar + Jacobi/Givens refine；正交性、signed permutation、flat/tie、trace、near-optimum separation。旧R*不得warm start。指标至少覆盖原Lab12固定G/UX/UU及SL0、signed matrix AJD、self/offdiag/interaction两方向（a*b反例）、gradient/UX组合、跨X组、normal与可靠性消融。基于T筛选统一配置标development。VAL-A按数据支持/稳定性/预测选择；VAL-D对固定候选独立重估矩阵/目标选唯一R，不能根据T挑。跨尺度候选共用锚点、测度、候选R、随机数；覆盖不同须报共同子集对照与全体结果。
Oracle仅锁后：O-ideal T及真实函数；O-affine 固定Z仿射映射真实T；O-bent 三次等映射；O-noisy 原始观测；F/P/D盲估计。桥接只诊断，区分f(E[T|Z],x)与E[f(T,x)|Z]，有域限制记mask；不是必过前提。分别报告估计器误差、指标失效、优化失败、坐标/表示上限及无法区分项。局部和全局Oracle分开。

## 7. 工程独立性、自动归档
只新建 metric_lab/15_data_supported_curvature/ 和 outputs/metric_lab/15_data_supported_curvature/。旧Lab13/14和所有历史代码、环境、数据、输出只读。先git worktree list、资源和路径核查，再从含本协议commit创建独立worktree/branch（建议lab15-data-supported-curvature）；不在旧worktree pull/checkout/stash/clean/reset，不停旧进程、不改其依赖或资源分配。CPU默认2 workers、BLAS1（子进程），内存≤可用25%且最大8GB，GPU默认禁用，确有剩余才本lab串行使用，不收费。source-root与output-root明确绝对路径；输出/cache/log/lock命名隔离。运行中状态以实际进程为准。
每波开始写hypothesis.md、resolved config、registry、source hashes、expected_jobs和budget。每job原子落盘（tmp+rename），保存结果/状态/错误/trace/seed/cache key；完成任务hash核对后resume，不覆盖旧run-id。锁定全部候选与SHA后才启动eval；partial lock仅评价已锁子集，缺项计分母。每波结束即使失败/中断亦自动：
1. 汇总全部expected jobs与status，保存manifest、registry、fits/cache index、blind R、locks、metrics、UT、figures、logs、failure taxonomy、复现命令。
2. key.zip含小型结果、图、配置、代码SHA、锁和失败记录；大数组另列相对路径/SHA/size，不打包原始数据或checkpoint。testzip+校验。
3. append wave_index.jsonl 与 EXPERIMENT_LOG.md；自动重建 README_RESULTS.md 保留失败、更正和每波完整分母。只提交本lab代码和小型报告到独立分支，push后才开展下一波；权限失败保存local commit和retry命令，不假称已push。不自动merge main，不force-push，不git add -A。
输出树：outputs/metric_lab/15_data_supported_curvature/frozen_inputs/、<run-id>/{manifest,registry,jobs,cache,fits,blind,locks,eval,results,figures,logs,archive}/、wave_index.jsonl、archive/<run-id>_key.zip。
重点表：source_manifest.csv, acceptance.csv, audit_overlap.csv, support_coverage.csv, scale_diagnostics.csv, weak_moment_diagnostics.csv, density_score_diagnostics.csv, basis_energy.csv, proxy_pareto.csv, geometry_rank.csv, identifiability.csv, oracle_screen.csv, blind_recovery.csv, deployment_recovery.csv, fixed_coverage.csv, seed_robustness.csv, failure_categories.csv, runtime_budget.csv, candidate_lock.json, algorithm_lock_DSC.json（T1成功才生成）；UT/rotation/Gram NPZ与30模型热图、跨尺度曲线、最优3种真实候选UT、原/平滑/weak/oracle同指标对照、四个历史困难模型A8L/A10/A10L/A11L诊断。每条结果标轨道、estimand、channel、frame、测度、覆盖率、超参、split/seed、source hash、validity。
每波不只报最好结果，报所有固定配置和NA分母；per-model union单列。

## 8. 停止、失败与交接
失败分类：support/variance、density-score偏差、平滑偏差、响应目标不一致、曲率与轴识别无关、坐标弯曲、representation ceiling、优化、工程。若D矩精确但目标仍不识别，先研究基覆盖/符号/轴间对比，不盲目提高样本；若F/P预测等价且恢复不改善，拒绝高频误差足以解释的假设；若normal投影丢掉所有信息或秩不足，明确该路线不适用而非补假值。用锁后oracle诊断不能生成模型专属规则。若仍有不同数学假设且预算允许，继续下一波；若T1成功，冻结完整部署规则与CLI；若数据/资源/权限/不可识别性导致明确边界，保留可恢复状态并交接。不保证任意生成模型原轴可识别：a*b可旋转成平方差、各向同性H无方向、线性函数H=0；真实参数与可观测等价参数化的区别须诚实说明。
最终交接：实际分支/commit、命令、30模型每项结果、T0/T1/部署、每波ZIP、最佳固定公式、消融、失败原因及置信限制。所有未运行项标未运行。

## 9. 实现入口
见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) 的方法、默认网格、数学验收、CLI和文献来源。命令是待实现合同，不是已存在脚本。先建立独立worktree、START_HERE.md、EXPERIMENT_LOG.md、README_RESULTS.md；DSC-00通过后优先执行DSC-A和B。A必须能够单独无checkpoint运行；全轨道共享的仅是经过验证的冻结观测输入和通用纯数值工具。
