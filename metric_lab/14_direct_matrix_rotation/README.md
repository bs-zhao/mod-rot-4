# Lab 14 / DM — Direct Matrix Rotation：完全不使用 Decoder 的独立研究 Pipeline

**文档性质：完整执行协议，尚未实现或运行。** 这是交给一个从未接触 mod-rot-4 的 AI coding/research agent 的自包含任务书。执行者需依次完成源码核对、输入冻结、数学验收、代码开发、真实实验、自动保存、失败诊断、迭代与确认。不能只写代码、画流程图或完成一次 pilot 就停止。科研目标是一个固定盲算法在全部30个模型上成功；不承诺此结果必然存在。所有结果、失败、资源限制都必须如实保留。

本项目与仍在执行的 Lab 13（Sobol / Decoder correction）**并行、互相独立**。不接管、停止、重启、修改或等待 Lab 13 的任务；不以其新结果作为本 Pipeline 的输入依赖。

## 0. 给新 Agent 的项目背景

### 0.1 我们已经有什么

这是一个从行为数据发现心理学/决策模型及个体差异的研究项目。每个模拟数据库包含若干真实参数 T_s（只用于评价）、每个被试 s 的刺激 X_st 及其实际响应 Y_st。已训练的 Neural Process（NP，包含 latent encoder 与 decoder）将每个被试的全部行为编码为 k 维 Z_s。Stage A 已确认这些冻结 Z 可以较好地线性预测真实参数 T，但 Z 的坐标轴未必对应单个参数。因此 Stage B 研究能否只依据行为信息对 Z 进行正交旋转，找到可解释的个体差异轴。

整个项目区分：
- Stage A：数据生成、MLE/identifiability precheck、NP 训练、提取 Z、线性 Z→T 恢复检查；已经完成，本轮冻结。
- Stage B：只改变 latent basis，寻找 U=RV。监督 R* 是已用 T 找到的恢复参考，只允许评价使用。盲旋转的目标是逼近监督恢复质量，不是重新训练 NP。
- Gap 1：某个结构原则在真实函数/理想参数坐标是否支持原轴。
- Gap 2：真实结构能否由可观测数据可靠估计；Lab14 特别区分有限样本、Z 测量误差、响应估计对象、模型近似误差。
- Gap 3：仅使用允许输入实际搜索 R 是否恢复原轴。Oracle 成功不是进入盲搜的必要条件。

历史证据（只作背景，不作拟合输入；读取当前对应文档确认）：
- Lab10/11：锁定 UX Hessian 稀疏指标在原12个模型上11/12，新18个模型5/18。
- Lab12 W5pilot：1086个候选，35个指标30/30 Oracle 局部 Perfect，7种指标30/30 Oracle 全局 practical；最佳固定盲配置18/30，事后并集26/30。A8L、A10、A10L、A11L 未解决。
- Lab13 截至2026-12-12 的阶段报告：W6A 1629个 Sobol/PCE 指标初筛，157配置实际盲搜，最佳14/30；W6B 11/30；W6C 有限步长差分最佳16/30（seed31）、新种子17/30与18/30，三个种子均通过15/30；同指标匹配锚点的仿射真函数桥接28/30，冻结 Decoder 15/30。桥接使用 T，仅为诊断；W6D 正在用 Y 修正 Decoder。
- 关键现象：即使输出预测极好，Decoder 的曲率模式仍可能严重不同于桥接真函数。这可能来自 decoder approximation、潜变量误差、E[Y|Z,X] 与 f(E[T|Z],X) 的差异，不可单凭桥接断定是哪种因果机制。

Lab14 的新问题：**如果彻底删除 Decoder，从真实观测矩阵 Z、X、Y 本身出发，能否识别原参数坐标？** 先做不拟合响应面的纯矩阵统计，再利用被试内重复测量及直接统计回归。任何方法均不得借用 Decoder 的信息。

### 0.2 源码导航（只读，当前仓库为准）

仓库 https://github.com/bs-zhao/mod-rot-4 。开始前读取以下路径，不要求看完每个旧实验才能开工：
- [Lab12 README](../12_functional_structure/README.md)、[Lab13 阶段报告](../13_sobol_rotation/README_RESULTS.md)
- [历史盲 payload](../08_wave4_2_second_wave/wave2/blind_inputs.py)、[恢复评价](../08_wave4_2_second_wave/wave2/evaluate_recovery.py)、[优化器](../08_wave4_2_second_wave/wave2/optimizers.py)
- [数据来源约定](../03_s9_metric_curves/s9curves/sources.py)、[冻结面板适配](../12_functional_structure/io_adapter.py)、[A18 payload 导出](../11_a_series_w4/run.py)
- [模型注册](../../models/src/modrot4/model_specs.py)、[A系列实现](../../models/src/modrot4/a_series.py) 仅在隔离的 prepare/eval/oracle 进程查阅；盲算法不得依赖模型定义。

历史适配器会加载 checkpoint 或真实参数，即便最终丢弃它们，**不得直接 import/load 作为 Lab14 盲接口**。实现本实验自己的最小读取器。历史评价和通用纯数值 optimizer 可只读复用，确认 import 不触发不允许的 I/O。

## 1. 不可变的项目约束与并行隔离

### 1.1 固定面板（所有结果分母30）

    C1 C2 C3 CR3 CR4 CR5 C1L C2L C3L CR3L CR4L CR5L
    A1 A2 A3 A6 A7 A8 A9 A10 A11 A1L A2L A3L A6L A7L A8L A9L A10L A11L

15个基础函数族各有 binary choice 和 L（带噪连续 logit）版本；每个 toy 的真实模型身份仅用于调度和恢复评价。既有 A4/A4L 已因结构不可识别删除；A5/A5L 不在冻结 A18 面板。不得删除困难模型或改公式、T 分布、参数化、输入设计、被试/试次数、噪声、已有数据、split、已有 NP、beta、latent dimension、Stage A threshold、S7/S8/S9、checkpoint 选择或恢复标准。不能用新的更好 Z 取代主面板的 Z。不得从历史多组训练结果按 T 选择更有利的 checkpoint。

### 1.2 Decoder 零参与（强于 Lab13）

盲算法允许：冻结 Z、实际 X、实际 Y、被试/试次索引、TRAIN/VAL/TEST IDs、观测响应类型、由这些数据计算的统计量、已有 scaler 的非模型数值（如确有必要）、固定 bank 的真实观测行。TRAIN 为拟合数据，VAL 为盲模型选择及复评；TEST Y 不得用于拟合、模型选择、搜索或停止判定。主实验 S9_2 使用全体 Z 的边际 mean/std 是历史固定约定，另报 TRAIN-only scaler sensitivity，不替换主口径。

禁止：加载 checkpoint（含 torch.load 读取 weights/extra_state）、加载 Decoder 对象、网络预测、预测 logit/p、decoder query、从 decoder 采样 Y、D1 distillation、decoder-offset regression、使用 Decoder 派生 Hessian/代理/缓存、使用其它 lab 的最佳 rotation 作初始化。禁止根据 T、R*、真实 f、模型专属参数范围或历史恢复结果选择单个模型的 loss。即使为 warm start 也不行。统计回归直接拟合观测 Y 是允许的，但必须和“完全不拟合函数的纯矩阵方法”单独报告。

允许的例外仅有隔离的评估/数据导出：prepare 读取已有源文件中的明确白名单字段（不读真实参数值来产生盲特征），eval 读取 T 和 R*，oracle 读取真实函数；可读取 checkpoint 文件名/已有 SHA 字符串作来源标识，主实验无须读取其字节或反序列化。若未来可选的 disjoint-context Z 诊断必须使用冻结 Encoder 权重，另立实验、单独授权与记录，不属于本轮 decoder-free 主算法；本协议默认不执行该步骤。任何 Z 替代不计入主面板成功。

### 1.3 正交变换

列向量 V=Z（s9）或 V=diag(sd_all)^-1(Z-mean_all)（s9_2）；U=RV，R∈O(k)。代码行矩阵 U=V@R.T。只允许 R 是优化变量（统计估计器可有自己的盲超参数）。不准白化后把非正交变换作为主结果，不准 scale/shear/nonlinear latent map/额外轴/降维替换。内部回归可以使用可逆数值预处理，但必须转换系数回 V，最后输出严格正交 R。中心化在固定 base frame 完成，旋转时一致变换；不要每次按 U 方差重新标准化。正交误差 ||RR^T-I||_F<1e-8。允许符号和排列不唯一。

### 1.4 与 Lab13 互不影响

只新增 metric_lab/14_direct_matrix_rotation/ 与 outputs/metric_lab/14_direct_matrix_rotation/；旧 models、nn、docs、Lab01–13、历史缓存和原始输出全只读。项目总览入口如需新增仅创建新的独立文档，不改旧文档。不得修改任何旧运行脚本、CONFIG、共享 BUDGET 字典、环境依赖、全局环境变量、缓存目录、job queue 或进程优先级。禁止 git reset/clean、覆盖旧输出、在旧实验正在使用的 worktree 执行 checkout/pull/stash。不要清理 Lab13 临时文件或终止其 PID。

推荐执行布局（先查实际机器与 Git 工作树，以下为示例，不能假装路径已存在）：
- 原 repo worktree 保持 Lab13 运行；从当前包含本 README 的 commit 创建独立 git worktree/branch，例如 lab14-direct-matrix。使用 git fetch 但不在原 worktree pull/checkout。独立 worktree 的源码根与数据根分离。
- --source-root 指向原 frozen outputs 的绝对路径；--output-root 指向 Lab14 专属目录；--source-root 只读。若需大数组 mmap，生成到 Lab14 cache。禁止复制几十GB旧数据到不必要的位置。
- 独立 branch 自动提交并 push 每波 Lab14 的源码、小型报告及表格；不要自动 merge/rebase 到正在运行的 main，不 force-push，不 git add -A（只 add 明确 Lab14 路径）。如权限不支持 push，保存本地 commit hash 与待推送命令，继续实验。
- 使用现有 py11，只读检查 numpy/scipy/sklearn/pandas 等版本。新依赖如确需安装，创建 Lab14 独立环境，不能修改共享 py11。CPU 默认 jobs=2，BLAS=1 thread/worker（仅子进程设置），内存预算默认取当时 available 的25%且最大8GB，实际按机器剩余资源调整。GPU 默认禁用；旧实验占用资源时 Lab14 降低自己的并行度/暂停自己的新 job，不抢占旧任务。记录 CPU/RAM/GPU、磁盘剩余量和实测速率；不可擅自创建收费计算。
- Lab14 每个 run/job 具有独立锁文件、临时目录、logs、seed、cache namespace。仅在自己输出目录删除已确认过期的 tmp。多个 worker 写同一 job 必须互斥。捕获 SIGINT/Windows 中断，保存状态，支持 resume。数据源变化即停止受影响 job，不能 silently use new inputs。

## 2. 数据接口：从零构造最小矩阵输入

原12模型：
    outputs/metric_lab/08_wave4_2_second_wave/W2r1/blind_payload/<toy>.npz
    outputs/metric_lab/08_wave4_2_second_wave/W2r1/eval_only/<toy>.npz
新增18模型：
    outputs/metric_lab/11_a_series_w4/A18r1/payload/<toy>.npz
    outputs/metric_lab/11_a_series_w4/A18r1/eval_only/<toy>.npz
A18 冻结选择清单 outputs/a_series_stage_a/selected_runs.json。

检查实际文件存在、metadata、shape。历史 blind payload 字段：
    z[N,k], x[M,p], y[M]（或单列）, subject_index[M],
    counts[N], starts[N], split_train, split_validation, split_test,
    x_mean[p], x_std[p], meta(JSON), optional fixed_bank[J,p].
meta 包含 toy/cls/checkpoint_file/y_mean/y_std/x_domain/hashes。
历史来源 s9curves/sources.py 明确：S1 dataset 的 y（若存在，否则 choice）是**实际观测**，L 版为连续 noisy logit，非无噪 oracle。S5 latent.npz 的 z 对应全部观测试次 context，且保存 dataset/checkpoint hash 和 *_ids。

Lab14 prepare 仅提取白名单数组，输出专用 payload：
    Z (float64 or source dtype), X, Y, sid, tid(optional), counts, starts,
    train_ids, val_ids, test_ids, response_kind (binary/continuous),
    bank(optional), frame center/scale, data hashes.
不得包含 T、f、Y_true_eta、probability prediction、R_star、checkpoint path、generator category。既有 payload 的 meta 仅白名单提取 response kind / hash，禁止向 metric 暴露 toy ID。固定 bank 必须实际验证每被试的 X/行顺序一致；可利用 S1 trial_index 对齐，不要凭模型名假定 bank。随机 X 每被试每试次保留其完整实际行；不得构造反事实 X 组合用于主数据拟合。

若旧 payload 缺失：
1. 读取旧 registry/selected_runs 定位冻结 S1/S5（不得改旧选定路径）。
2. 在专用导出进程使用 np.load allow_pickle=False，仅读 S1 x、y/choice、subject_index、trial_index、trial_counts 和 S5 z、split IDs、context_mode、hashes，直接导出，不调用会 torch.load 的旧 loader，不读 T 值。
3. 验证 S1 文件 hash 与 S5 保存 hash；checkpoint hash 仅作为已有 provenance 字符串。直接由实际 TRAIN X/Y 计算新统计估计器所需 scaler，不需要 S3 scaler。评价另用已冻结 eval_only 或专用 eval 导出 T 和 R*，不重新拟合监督参考来替换旧标准。
4. 缺 S1/S5/eval 文件必须列绝对路径及恢复办法；不重训、不造替代数据、不跳过分母。

输入验收：
- N、M、k、p、counts sum、starts、sid 与 Z 行索引一致；检查 finite、binary Y∈{0,1}、continuous Y 非错误概率/无噪真值；验证 train/val/test 无重叠、覆盖完整。
- S9_2 ddof=0 全 Z scaler 可逆，与冻结 S8_2 scaler 在 eval-only 中一致。零方差轴报错，不降维。
- 每个真实被试是一簇，不把 M 次 trial 当 M 个独立被试。默认每被试权重相等，每个 trial 权重 1/count_s，再整体归一；另报 trial-weighted sensitivity。
- 盲计算 worker 的文件中只保存 TRAIN/VAL 的 Y/X 及对应索引；TEST Y/X 不提供给该 worker。全体 Z 只用于既定 frame scaler 和锁定 R 的应用，搜索与估计仅用允许的 TRAIN/VAL Z。prepare 可以保留完整源数据，但须物理分离盲计算输入和评价输入；不以仅靠代码约定不读 TEST Y 代替隔离。
- 只拟合 TRAIN；VAL 分成 blind-VAL-A（调估计器）和 blind-VAL-D（独立数据复评）按固定 seed 的被试分组划分，保留原 val/test 集不动，记录 IDs 与最小样本。若 D 太小则声明不足，使用预注册 TRAIN cross-fit replicate + 原 VAL 的单一比较，不能挪用 TEST Y。
- TEST T/R* 仅在锁后评价。迭代反复查看同一 TEST benchmark 是 development，不是独立泛化。
- 保存文件 SHA256、array hashes（dtype/shape/bytes）、来源 commit、大小和时间戳；禁止盲进程读取 eval_only、历史输出旋转、model_specs、s9curves/surfaces、checkpoint 及无白名单数据。独立进程、明确文件 allowlist、audit hook + monkeypatch 测试；拒绝访问而非仅不使用返回值。程序防火墙是防意外泄漏，不宣称操作系统安全沙箱。

## 3. 研究目标、评价与验收标准

真实函数族之间必须使用同一固定指标/估计器/超参数/搜索/坐标规则，或同一**预先写明且只使用盲数据**的 adaptive rule。可以根据 binary/continuous 使用对应统计 likelihood，根据 X 是否为实际固定 bank 使用同一预定义数据接口；不允许按生成公式、toy name、T 或恢复结果选不同算法。

在 TEST 上 C_ij=corr(T_i,U_j)，Hungarian 匹配 max sum |C_ij|，MCC=matched mean，MCC_min=min matched，leak_max=max unmatched |C|。使用冻结同 frame 的 supervised_MCC（TRAIN fit R*）。原 Lab05/11 主标准不变：

    MCC >= supervised_MCC - 0.05
    leak_max < 0.2 for C1,C2,C3,A2,A6,A9 and their L versions
    leak_max < 0.3 for all other panel members

严格小于，不能四舍五入后通过。报告所有模型统一 .2/.3 与 gap .02 作补充，不替代主标准。报告每个参数及 signed/absolute UT 矩阵、R、signed-permutation distance、监督参考 leakage。MCC 不等于参数可识别的数学保证。

T0：同一个固定配置，在30/30 pilot 全部通过。
T1：锁定算法在全部30个模型 × 3 estimation/resampling seeds(31,73,101) × 3 search seeds(31,73,101) 的270次中全部通过；由与这些候选独立的 D 盲数据/重估缓存选出的每模型最终一个 R 也30/30。不能对9次按 T 挑选最佳。数据集固定，三个种子只是抽样/数值稳定性，并非三份独立被试样本。若多个种子实际使用完全相同的确定性全数据估计器，明确记录 estimation seed 无效，不把重复当独立证据；仍做独立 subject bootstrap/分割稳定性另报。
T2（后续）：独立新函数族/数据/NP的冻结泛化，本协议不生成新主面板数据。

任何模型 NA/flat/error/未跑完计入30分母，单独记录 reason。事后 per-model best/union 只作诊断，不是通用算法。最低目标是完整查明哪些方法失败以及原因；达到 T1 才允许宣称本面板稳健通用，不能保证任意生成函数的无监督可识别性。

Oracle 对照：仅 eval-only 可把 Z 替换为 TRAIN 标准化真实 T，或在实际观测点用 f(T,X) 的确定性 eta/prob/mean 作响应。分四种：O-ideal (T, deterministic mean)、O-noisy (T, observed Y)、O-affine (原 Z, f(BZ+b,X))、I-data (原 Z, observed Y)。所有 oracle 都在相同实际 X/subject IDs；bounded affine 超界只用于明确标识的共同合法子集，不改主盲数据，不将子集成功等同全样本。O-ideal 与 I-data 不一定估计同一函数，尤其 binary 概率 vs logit；分别对齐通道。纯矩阵方法没有传统解析函数 loss 时，O-ideal 是有限观测设计下的参考，并非 exact continuous-domain Oracle。能计算时报告 Oracle ideal/transfer；不要求 Oracle 成功才能盲搜。

## 4. 共同数学设施（所有波复用）

### 4.1 原始观测与权重

对被试 s 的 V_s，trial t 的 X_st,Y_st，定义固定中心 v_s=V_s-mean_TRAIN(V)；q_j(X) 是预先在 TRAIN 拟合的 X 特征，含常数、中心化线性、二/三次项、splines、RBF 或完整 bank trial dummy。对 binary 使用原始 Y、中心化 Y 或合法 residual；连续原始 noisy Y。所有 X 特征必须记录原始含义、basis normalization/gram、训练拟合参数和列序。对于 correlated X，用 partial residual/联合回归或固定正交特征作不同 estimand；正交 basis 可能依赖列序，必须做列排列敏感性，不能说某正交列就是原始 X_j。

定义可选 nuisance e=Y-m0(X)，m0 仅由 TRAIN 数据估计，binary 用 logistic/probability，continuous 用 ridge/spline；nuisance cross-fit 按被试分组。比较 raw Y、global-centered、X-only residual、within-X-bin centered、subject-centered（可能移除截距，须与 mean-preserving 版本同时保留）。禁止对 Y 从全数据拟合去掉真实潜变量作用后当通用处理。

### 4.2 固定 base-frame 张量与旋转缓存

定义 A^(r)_s=v_s^{⊗r}，或通过中心化对称张量和控制低阶项得到 \tilde A^(r)。r=1..4。对于旋转，A_R=(R^{⊗r})A（使用一致的 flatten convention）。样本 Gram、响应加权矩、回归系数等可做多轴张量收缩。完整总阶、对称多项式空间在正交变换下封闭；使用归一化 symmetric tensor / multinomial factors，避免不同重复索引引入假稀疏性。只缓存精确代数可变换的对象。逐轴标准化、lasso selection、rotated quantile bins 等会随 R 改变，不能直接用旧系数旋转假装等价，必须重新估计或标近似。

矩估计保留 signed tensor M；若要能量，先旋转 signed M 再平方，不能将 M^2 当作矩阵直接旋转。若需要多组平均平方，缓存各向量的 Gram sum；cross-fit 能量使用 sym(A B^T) 可能非 PSD，不可以直接 np.maximum 后称无偏。保存 raw cross-product、负质量与误差条、独立 split 的正偏/负值诊断、统一 shrinkage/PSD projection sensitivity。强度与支持稀疏分开。所有数值分母以相对块尺度定义；零块单独目标 flat/undefined，不当完美。

### 4.3 通用指标库（先实现数学 Feature，再注册指标）

对非负能量 e，q=e/sum e，n 为有效独立 cell 数（上三角不重复对角）；实现下列 scalar：
- rational Soft-L0 = mean(q/(q+c/n)), c=.003,.01,.03,.1,.3；
- exp Soft-L0 = mean(1-exp(-q/(c/n))), c=.01,.03,.1；
- fractional Lq = sum(q^p)/n^(1-p), p=.1,.25,.5；
- Hoyer complement = (L1/L2-1)/(sqrt(n)-1)；
- entropy = -sum(q log q)/log(n)；
- tail L1/L2（去掉 top r=1,ceil(.25n),ceil(.5n) 后的归一能量；定义 L2 为 sqrt(sum tail q²/sum q²)）；
- logsum = mean(log(1+q/(c/n)))/log(1+1/c), c=.01,.1；
- 多尺度 soft-L0：log-uniform c∈[.003,.3] 固定9点平均。
对 target subset 若用全块能量归一，则保留 share 或 soft support，不重新把 subset sum 归一为1。区分 self curvature、mixed interactions、unique support。n=1 constant、零块、NaN、负能量按注册规则处理。对不定 signed matrix 做 offdiag Frobenius energy、diag share 或对 signed entries 先平方后做 sparsity，不将其称 PSD 协方差。

对每个 feature block 自动注册：
- GLOBAL 所有 scalar；
- ROW/COL/TENSOR-AXIS：每组先归一，等权 / sqrt(mass) / mass（a=0,.5,1）；scalar 至少 rational c=.01/.03/.1、fractional p=.1/.25/.5、Hoyer、entropy、tail top1；
- SELF / MIXED / ORDER / PARTICIPATION：子集能量占比、soft support、参与轴数、每轴自身非线性相对于一阶作用的比值 δ=.001/.01/.1；
- CONDITIONAL：先分组估计再算 loss 后平均 vs 先聚合能量后算 loss；等权/被试权/能量权。max 与 smoothmax（temperature .05,.2）；
- JOINT-DIAG：多个 signed symmetric matrices J_l 的 sum ||offdiag(RJ_l R^T)||² / sum ||J_l||²；每组等权归一版本。也比较 self share（反方向）、整体 sparse（允许必要 offdiag）；不得预设对角一定正确；
- PROFILE：不同阶/不同刺激基函数/不同响应特征的逐轴专一性、Hellinger/cosine overlap、条件 profile entropy；
- FUSION：跨不同信息块的核心指标固定权重 .25/.5/.75，两项、equal 三项、Haar median/std 或 MAD 标准化；Haar 64/200 rotations 固定参考，SD 极小为无信息，不能除近零后放大噪声。主候选以固定块能量作权重，避免每个 R 改变权重导致虚假改善；
- ADAPT：仅盲 reliability（split-half agreement、crossfit SE、预测 VAL error、可识别 block 的总能量）确定权重，ratio cap 10:1，rotation-independent 为优先。无有效 component 时 flat；不允许按 toy 名选择 component。
- 历史对照 B01 global UX、B08 energy-weighted row、RWGL .75 row+.25 global、SL0.UXUU.e{.01,.03,.05}（UX 与 UU 分别归一、UU上三角含对角，sum v/(v+eps²)）、Fz.A+B+C（完全按历史源码公式）。仅当对应统计对象有定义时使用，明确是矩阵估计版而非历史 Decoder Hessian 的精确 replay。

注册表每行 ID/family/formula/estimand/feature dependencies/frame/normalizer/params/missing policy/signed-permutation property/estimator/source/version/complexity。对完全等价配置去重并保留 alias；输出实际数量，不人为设目标数。推荐首波原子+核心融合约数百项，后续只追加通用候选。不可根据真值只保留成功 ID 而丢弃失败日志。所有 loss 越小越简单。

## 5. DM-A：纯观测矩、响应加权张量（完全不拟合 Z→Y 函数，第一优先）

假设 H-A：从实际数据的低阶/高阶统计矩能够直接识别功能轴，不需要学习 Decoder 或另一个完整响应面。

### A1 直接矩
在 TRAIN 上，以 subject-balanced 权重计算：

    M[r,q] = sum_s w_s v_s^{⊗r} [mean_t e_st q(X_st)^T]
    r=1,2,3,4; q=1,X,X², X pair products, X-basis
    M[r,q](R) = R^{⊗r} M[r,q]

r=1,q=X 对应 UX-like matrix；r=2,q=1 对应 UU-like signed matrix；r=2,q=X 为 UUX-like tensor。r=0 仅 nuisance/control。注意这些是统计矩，不是 Hessian/纯 ANOVA energy，不能直接解释为导数。

- M01 raw centered tensor moments，M02 covariance-corrected second (vv^T-Cov(v))，M03 symmetric Wick/ cumulant-like corrections（只有高斯下才有对应 Hermite/Stein 解释），M04 empirical orthogonal projection residualizing lower total-degree subspace（fit in base frame; 整个同阶空间一起 residualize，保持 rotation equivariance），M05 nuisance-adjusted moments，M06 outcome transforms：continuous y²/absolute residual/quantile indicators，binary 不重复 y²=y。多响应变换先固定 TRAIN thresholds。
- 对每个 q 组计算 M[1,q]、M[2,q]、M[3,q]、M[4,q]；逐层控制低阶、主效应与 cross terms；比较 raw vs residualized。高阶矩极端值使用整张量 Frobenius norm 预定截尾（.99/.95）和 subject bootstrap，不能按 R 或模型结果裁剪。
- 除全局 signed mean 外，使用不同被试局部区域、刺激簇、多 split replicate 的平方/交叉积矩，防止正负抵消。被试局部区域依据固定 V 欧氏距离/kmeans（不依赖 R），不在每个候选上重分组。
- 直接累计充分统计量，不创建 M×k^4×p 的巨型数组：先 per-subject reduce qY，再乘 N×symmetric tensor；按 chunk 或 bank columns 处理。缓存 signed tensors、covariance、conditional replicate grams。
- 指标：Section4.3 的 UX-like/UUX/UU/UUU/UUUU 稀疏与 self/mixed、joint-sparsification、row/col、mean/modulation、profile；联合 M1+M2、M1+M2+M3、M1 X-role + M2 self、M2 mixed + M3 self、Fz/固定融合；纯 M2 对角化、PCA/ICA 只作 negative/alternative control（若 ICA 给非正交矩阵，必须明确 orthogonalized projection 为另外配置，不能直接当主 R）。

### A2 条件统计矩与 sliced response
- 固定 bank：每题独立估计 M[r,j]=sum_s v_s^{⊗r} e_sj，全部实际题目行；以跨题平均、同类 X 聚类及 mean/contrast 分解进行共同旋转。无需 X 外推。
- 随机 X：TRAIN X-only kmeans K=8,32,64,128；或连续 kernel features（bandwidth median×.5/1/2），统一最小有效被试数门槛（默认50，报告不足组，不根据 T 删除）。对各组响应残差、一阶/二阶/三阶矩做同一 loss，组等权/样本权。
- Sliced inverse regression / SAVE / principal-Hessian-direction-like matrices：按 continuous Y 的 TRAIN quantile bins 4/8、binary 0/1，估计条件 E[v|bin]、Cov(v|bin)，比较 baseline covariance 的差异；再按 X groups 条件化。不能直接套 iid trial 理论或将相关非高斯 Z 的 Stein 公式当准确。用被试聚类 bootstrap 估计可靠性。
- 对二阶条件矩联合对角化、联合 self sparsity、joint mixed sparsity、全局 tensor sparsity。若单个矩秩低或全零，记录 subspace 未识别；不能把未被约束方向任意旋转然后称恢复。

DM-A 交付：全30模型，两 frame，全部注册原子初筛及至少各族代表实际盲搜；输出 conditional moment/SNR/negative cross mass 与失败机制。第一波优先在本地 CPU 运行，可与 Lab13 同时进行。

## 6. DM-B：被试级行为特征矩阵（第二条主路线，重点）

假设 H-B：重复测量提供了单纯 pooled conditional mean 丢失的可识别信息。先用真实 X_s,Y_s 构造 B_s，再研究 Z→B；B 不含任何真实参数或 decoder prediction。

### B1 经验特征（不拟合完整函数）
    b_s,q = mean_t[ q(X_st) (Y_st - nuisance(X_st)) ]
另保留 mean Y、response variance、按刺激量/分位数组的响应率及条件 contrasts。对不平衡 X 设计使用 per-subject feature mean 与 pooled TRAIN Gram/residualize correction；报告 feature variance 与观测覆盖。不能将 random-X 的不同试次列直接当成同一题。

### B2 被试独立/分层回归
使用共同 TRAIN-X basis phi(X)（intercept、degree1/2/3 多项式、B-spline df4/6、RBF center8/16/32、随机 Fourier features 16/32，固定 basis 编号），拟合每被试：
    continuous: y_st ≈ phi(X_st)^T b_s
    binary: logit P(y_st=1) ≈ phi(X_st)^T b_s
ridge λ=1e-4,.001,.01,.1,1 relative to standardized Gram；binary ridge 防分离，intercept 不罚。也测试 pooled empirical-Bayes hierarchical shrinkage/random coefficient，超参数只通过 TRAIN/VAL 内留出 trial 预测选择；不得将 Z 或 T 放入 B 的定义（否则与 Z→B 的关系自我实现）。保留原系数、uncertainty/covariance、convergence、trial heldout error，低可靠 feature 使用固定 shrinkage 或 reliability weighting，不按 T 删除。

### B3 固定 bank 响应矩阵
对真实共享 bank，B=Y[N,J]，J 实际题目数（历史 CR3/5 通常500，需验证）。binary Y 每格一次随机选择，不当真概率；continuous 为 noisy response。比较 raw row/column centered、split item features、TRAIN-only PCA/SVD feature directions 8/16/32/64（固定 signs/degenerate subspace 规则）、logistic PCA 或低秩矩阵补全（训练被试与 heldout trials 明确）。PCA 仅为 B 的压缩，不能变成 latent Z 降维。固定 basis 只在 TRAIN 学习；VAL/TEST 不参与学习，TEST B 不供盲选择。

### B4 Z→B 结构
- B 的多响应线性 ridge/OLS，系数 C[k,features]，在 R 后 C_R=R C（列向量约定一致）；行/列/global sparsity、mean-vs-modulation、Varimax-like orthogonal simple structure、Hoyer、Gini/tail、normalized loading energy；B covariance whitening（只对 B 而非 Z）作为单独盲 feature scaling sensitivity。
- Z 多项式 total degree2/3/4→B；完整正交可变换系数空间，分 linear / self / mixed / multiaxis / feature coupling；对每阶系数与 feature 聚合应用 Section4.3。
- 从 B 的不同 feature 组/试次 cluster 构造 C C^T 或其他 latent-axis matrices，联合稀疏化/对角化。用 B uncertainty 做 inverse variance cap weighting。
- B split-half：每被试以 seed 划分两组不重叠 trial，各自估计 B^a,B^b；跨半估计的 covariance/cross-energy 消除独立观测噪声（在条件独立和估计偏差假设下）。估计 E[(B^a-mean)(B^b-mean)^T]，与同半自积比较；也构造两半的 Z→B tensors cross-products。不能假设两个半 B 无偏或与使用全部 Y 编码的 Z 独立，明确测量误差限制。分层估计需只用对应 half 的 Y，禁止共享响应拟合导致假独立。
- 如果只用 linear Z→B 失败，优先保留非线性关系和重复测量信息，而不是换成另一个黑箱 NN。

DM-B 输出 B feature registry、per-subject fit stats、split-half reliability、bank coverage、ZB tensor cache、全30固定算法恢复表；可与 DM-A 的矩结合，但新融合另注册，不能从两波各取 per-toy best。

## 7. DM-C：直接观测 Y 的全局统计回归与系数稀疏

假设 H-C：显式统计模型的归纳偏置与冻结神经网络不同，可能更可靠地表示函数结构。

    g(E[Y|V,X]) = sum_{alpha,beta} c_(alpha,beta) P_alpha(v) phi_beta(X)
    binary g=logit; continuous g=identity.

完整 latent total degree D=1,2,3,4（5仅在预算及 VAL 支持时），X feature basis 同 DM-B。latent 多项式保留常数与完整阶内子空间，使用 normalized symmetric tensor/普通多项式精确代换或 isotropic Gaussian Hermite（只作固定参考度量，不宣称实际 Z 独立高斯）。多项式系数平方并非一般实际设计下的 Sobol 方差；另报 actual-design Gram-based projection energy，使用 full block Gram，不能将相关 basis 的 individual diagonal energy 当严格可加分解。比较 coefficient-support sparsity 与预测效应能量。

### C1 fitting
continuous: sufficient statistics A=Σw ψψ^T,b=Σw ψY，ridge/OLS；binary: chunked IRLS/Newton-CG/LBFGS logistic，收敛/正则检验。λ=1e-8,1e-6,1e-4,1e-2,.1，按 feature scaling 相对值；同时使用 degree-wise isotropic regularizer（完整 symmetric tensor Frobenius）以维持 rotate/refit 等价；任意 per-column penalty 不等价，需单独重拟合。不要构造全 280万×数千 dense design；按 batch 累积，维数过大用 Kronecker/operator matvec/iterative solve；记录峰值内存、condition number、fit time。先 train-only 子样本 subject-balanced：512/2048/all TRAIN，trial cap64/128/all，最终使用足量数据。样本量根据有效被试数和 basis dimension 选择，禁止用低样本过拟合证明稀疏性。

### C2 channel and features
- Binary logistic 主分析；linear probability model 是独立 sensitivity，不 clip 后冒称 logit；probability-scale 与 link-scale 的简单性分别报告。
- L continuous identity 使用真实 noisy Y；不从生成式取得无噪声响应。
- 对固定 bank，使用 item-specific coefficient functions (multiresponse or grouped logistic), shared regularization; 对随机 X 用 global basis。不能把不同 bank 列拼新 X。
- 将拟合函数的系数从 V 转为 U：v=R^T u；验证直接代换预测不变，先缓存系数及 Gram，搜索不重复处理所有原始行。拟合 PCE 时须用 observed TRAIN X/Y，不得调用 Decoder。可在明确固定的数学参考分布上分析代理的系数方差，但不能称观察数据的 exact Sobol。
- 结构指标：全系数 support、linear coefficients、self powers α_i>=2、mixed support>=2、multilinear 与 nonmultilinear 分开、每阶/每轴/每 stimulus feature 分组、relative self energy、UX/UUX 等。系数旋转需保留符号，能量归一规则同 Section4。
- 估计器选择只用 subject-VAL predictive NLL/MSE、校准、split-half agreement 与数值可靠性，固定一个盲规则。degree/λ 固定候选也可整面板比较，但不能按每个 toy 的 recovery 挑。

## 8. DM-D：直接数据局部回归、Hessian moments 与 cross-fitting

假设 H-D：W5 已证明某些 Hessian simplicity 有较强 Oracle 证据，直接由真实 Y 估计局部函数结构可能比神经网络更忠实。

对于固定 base-frame 锚点 (v0,x0)，W=[V,X]，使用实际附近样本：

    g(E[Y|W]) ≈ a+b^T(W-W0)+.5 (W-W0)^T H (W-W0)

Gaussian kernel / kNN 局部加权；binary local logistic，continuous weighted least squares。锚点由 TRAIN 真实 V/X 行或盲聚类中心（记录非实观测中心）；local distance 在固定 base frame 按统一尺度，不能随 R 重算 per-axis bandwidth；latent 可用 pooled SD 或原固定 Euclidean metric，X 使用 TRAIN scale。带宽 .25/.5/1/2×median distance；邻居被试数64/128/256/512；每被试 cap trials32/64/128 或全；锚点32/64/128/256。选择由盲 cross-validation / condition number / effective subject count / SE；设最小可识别性条件（设计 rank、ESS、最大单被试权重），不可靠锚点标 NA 和覆盖，不用真实恢复决定。

为随机 X 估计 H_UU、H_UX 及 gradient；固定 bank 主路线不求非观测 X 导数，改为每个 item 或 X-only group 内的局部 latent logistic/quadratic，使用不同观测试题的 slope contrasts 与 H_UU，完整 bank pooled fit/regularization；如补充连续 X 回归导数，仅标 extension estimand，不声称从实际 bank 唯一识别。对只有1个刺激维的模型保持全部 self/mixed/gradient blocks，不使用按模型特设 loss。

### D1 能量估计
naive E[hat H^2] 有正噪声偏差。以被试为单位，固定两组独立估计数据 A/B，使用同一锚点/参考 measure/scale，交叉积 E[hat H_A⊗hat H_B]（对称化）；同时报告每块 naive energy、cross energy、sampling covariance correction（Var estimate）、shrink-to-PSD sensitivity。A/B 估计各自的有效样本/偏差，不认为 crossfit 自动无偏；相同固定 Z 可能造成相关误差。对同一被试 trial split 另作有限样本诊断，不冒充 independent subject halves。用同一评价对象在各 R 的 Gram contraction：
    UX_j(R) = diag(R J_j R^T)
    UU(R) = diag((R⊗R) K (R⊗R)^T)
缓存 Gram 与 raw local coefficients；方向平方不能直接旋转 energy 矩阵。
- 估计 gradient、UU self/mixed、UX、条件组块；对可计算 third order 做谨慎 sensitivity（local cubic 或 spline）。
- 注册 Section4.3 + 完全复用 Lab12 的相应数学公式；必须用新 Lab14 observed-data caches，禁止复用历史 decoder moments。
- 重点复验 SL0.UXUU.e0.01、RWGL、Fz.A+B+C 及 W6C finite contrast 的数据版。用不同带宽的共同参考点直接估计，或局部多项式预测合法附近点；后一项只是 fitted-data surrogate，不是 actual observation，也不调用原 Decoder。
- 需要支持对局部估计量跨 subject-fold/anchor 的 SE，区分 objective prefers wrong 与估计噪声。如果 D 与 C 相似失败，继续 DM-E/F/G，不要只增大 Hessian 阈值搜索。

## 9. DM-E：直接复杂度约束下的预测（不以单纯 NLL 当旋转目标）

假设 H-E：真轴下，用更少的坐标特异项达到相同预测质量。完整无正则多项式在正交旋转下模型空间不变，prediction-only/NLL-only、纯 Frobenius ridge 是不识别旋转的 controls。

构造分组设计：
- group main u_i；group u_i×phi(X)；self nonlinear powers；pair/triple interactions；hierarchical heredity（同时测试允许纯乘积 without main 的版本，不能强迫真实乘积带主效应）；X-only nuisance 不作 latent sparsity 惩罚。
- group lasso / sparse group lasso / coordinate L1、elastic net、非线性项计数/MDL、按基函数阶惩罚。λ grid 采用 TRAIN 梯度 λ_max 的比例 [1,.3,.1,.03,.01,.003]（不同 R 下 λ_max 会变化；主比较用 base/Haar invariant common scale 固定 λ，per-R λ_max 仅独立敏感性），所有列在固定可解释规范下归一，不用每个 R 的任意 scale 作弊。
- 目标 A: min TRAIN weighted NLL/MSE + λ complexity（验证泛化）；目标 B: VAL loss + penalty × effective df；目标 C: 在与 dense rotation-invariant model 的 VAL loss 差 ≤δ（δ=.005/.01/.02 相对改善尺度，预先定义）时最小 active group count；若未达到精度则 penalize，不选择无预测能力的全零模型；目标 D: 复杂度-预测曲线 AUC（统一 λ path/预算）。
- fit-on-R 代价高，只先用共享 Haar/sweep rotation library，缓存 base design/statistics；候选优化用坐标下降/近端方法或 Givens 外循环，warm start 仅来自盲相邻 R 的 fit，不使用监督 R。所有 R 内层求解预算与 convergence tolerance 一致。对最优候选 D 独立 VAL loss 及 refit 验证。
- 固定真实模型从不参与 feature selection；符号/排列 invariance 必须验收。与 A/B/C 的 cheap moment loss 比较、必要时组合为 blind two-stage shortlist→refit，不允许根据 T 决定哪个候选进入某个模型。

## 10. DM-F：重复测量、条件分布与 Z 的测量误差（非单纯条件均值）

如果 DM-A–E 仍不能解决全部模型，不能直接断定 Z 坏了。区分：
    E[Y|Z,X] != f(E[T|Z],X) generally;
binary logit(E[sigmoid(f(T,X))|Z,X]) != E[f(T,X)|Z,X].
即使无限数据也不能保证从条件均值恢复原轴。利用重复测量探索不止均值的统计对象。

F1：对 B^a/B^b 的 subject-level cross covariance 和高阶 cross moments、共同方向估计，减少独立 trial noise。共同 bank 与 random X 的 feature estimand 区分。比较 conditional mean、conditional variance/covariance of responses across feature groups。
F2：估计 B|Z 的条件协方差/异方差，continuous 用 crossfit residual outer products，binary 通过 distinct trials 的 residual products（单次 Bernoulli 方差由 mean 决定，不是新独立信息）。条件矩、joint diagonalization、multilinear structure。训练/评估按 subject split。
F3：errors-in-variables / repeated proxy：B^a,B^b 是噪声代理，不自动等于 T/Z 的独立测量。只有明确识别假设成立时才做 IV/reliability correction/SIMEX，并在 synthetic 测试假设违反时的偏差。禁止用 T 拟合 measurement error；不能把 proxy covariance correction 得到的非正交矩阵直接当 R。标 exploratory，如果假设无法在当前数据检验，报告不可识别而非伪造纠正。
F4：盲分布对照：对 Z 单独 PCA/orthogonal ICA、fourth cumulant joint diagonalization，验证 Z 是否保有非高斯可分离信息；与响应统计的固定融合。高斯正则的 Z 可能近旋转不变，ICA 不保证。
F5：Z 使用全部 observed trials 的内生性诊断。主实验保留冻结 Z，不把 trial split 宣称与 Z 独立。现有数据内只能检测 split-half 行为特征、context 与 target 重合的潜在影响；若未来获得预存 disjoint-context Z，单独运行相同协议做敏感性。若需重新调用 Encoder，先报告所需独立授权与读取边界，不在本轮私自调用 checkpoint。
F6：诊断-only T→Z affine/非线性 residual、T|Z 的条件方差，用相同实际 X/observed Y 做 O-noisy、O-affine、O-ideal matched comparisons；不把这些信息送入盲算法。可以通过合成测量误差小例子检验原因，但不改变30个 test beds。判断回归失败是否可能来自 estimand，不能从相关现象断言因果。

## 11. DM-G：融合与后续研发（必须是固定盲算法）

A–F 每波结束比较互补性，但不能拼接 per-toy 最佳 R。先注册固定融合：响应矩 M1 + subject-feature coefficients；M2 self + B profile；global C polynomial + local D curvature；split-half reliability weighted blocks；group-prediction E + cheap A/B loss 的 coarse-to-fine；conditional moments across X groups + self sparsity；orthogonal ICA only as optional blind component。对每类用等权/.25/.75/固定 Haar z-score/盲噪声可靠性权重。不同 frame/不同估计器得到的 R 不能直接平均；需要同 frame，且比较 signed permutations，ensemble 在目标函数层面或明确正交共识（只用盲信息）。最终仍输出一个 R。

若做 learned blind selector，只允许无真值的 self-supervised/heldout predictive/reliability rule，不能用30个模型的 T 恢复标签训练选择器。使用恢复结果来挑选一个跨全部30相同的固定公式属于 development，允许但要标明。任何新方法必须从数学结构、可观察信息与失败诊断出发，不能根据真实公式为特定模型设计特例。

## 12. 独立实现文件树与接口

    metric_lab/14_direct_matrix_rotation/
      README.md                 # 本协议，保持原始版本
      START_HERE.md             # 实际运行接口、worktree、data path
      EXPERIMENT_LOG.md         # append-only 每波假设、结果、失败
      README_RESULTS.md         # 自动从各波摘要生成的阶段总览
      configs/
        panel.json
        source_manifest.json
        budgets.json
        registry.json
        wave_plan.json
      directrot/
        io.py                   # 最小白名单 payload，不 import nn
        prepare.py              # 独立导出
        firewall.py
        frames.py
        weights.py
        splits.py
        x_basis.py
        moments.py
        subject_features.py
        polynomial.py
        local_regression.py
        reliability.py
        predictive_complexity.py
        repeated_measure.py
        tensor.py
        features.py
        metrics.py
        registry.py
        search.py
        jobs.py
        lock.py
        archive.py
        eval_only/
          oracle.py
          recovery.py
          diagnostics.py
        report.py
      tests/
        test_io_firewall.py
        test_tensor_rotation.py
        test_moments.py
        test_subject_features.py
        test_regression.py
        test_local_crossfit.py
        test_metric_invariance.py
        test_search_and_lock.py
        test_resume_archive.py
        test_end_to_end.py
      run.py
      run_all.py
      collect.py
      reports/                  # 小型公开阶段报告和 summary tables
    outputs/metric_lab/14_direct_matrix_rotation/
      frozen_inputs/            # data hashes, minimal matrices
      <run-id>/
        manifest/ registry/ jobs/ cache/ fits/ blind/ locks/ eval/
        results/ figures/ logs/ checkpoints/ archive/
      wave_index.jsonl
      archive/<run-id>_key.zip

所有方法共用接口（示意，必须落实测试）：
    fit(payload_train, blind_config, estimate_seed) -> State
    features(State, R) -> FeatureSet
    loss(FeatureSet, metric_id) -> scalar/status
    search(State, fixed_config, search_seed, budget) -> R/finalists/trace
    lock(expected_jobs, outputs, source_hashes, registry_hash) -> lock.json
    evaluate(lock, eval_data) -> recovery tables
FeatureSet 包含 signed/raw block、energy、normalizer、shape、estimand、coverage、SNR、SE、validity、feature metadata。State 中不得藏 T、checkpoint、旧旋转。实际能量/统计矩缓存 key 完整含 data/frame/weight/basis/estimator/fit split/seed/dtype/config/code hashes；改变参数必须新 key/run-id。使用 atomic write tmp+rename，文件锁 job 独占，job table 可恢复；已完成 job 先核对 hash 后复用，不覆盖。只记录小型 SQLite/CSV/JSON 任务状态，不需要搭建服务器。

## 13. 数学/工程验收 DM-00（必须先完成）

1. 人造独立标准正态、非高斯、相关 Z，已知 linear/additive/interaction/self nonlinear 函数，binary 与 noisy continuous。验证一到四阶 signed tensor contraction 与直接在旋转后数据重新计算一致（float64 rtol1e-8），中心化/低阶残差 projection equivariance。
2. f=a*b 在45°旋转变成 .5(u1²-u2²)，证明最小化交互可能偏好错误方向；self sparsity 应识别不同结构。所有指标 signed permutation invariance；不满足则修复/单独非主候选。
3. PCE/monomial basis transformation 预测一致，ridge 在 invariant penalty 下 rotate/refit 等价；logistic IRLS 同样验证。相关 Z 的系数平方不得误标 Sobol。
4. synthetic known noise 下 naive squared estimator 的正偏、crossfit 条件成立时的改善；负值保留、PSD projection 单独测试。对同一被试重复 trial 权重与 split 不泄漏。
5. fixed bank 完整行/列索引检查，random-X 不错误 reshape；binary observation 不是 probability；L Y 为 noisy actual。
6. source manifest/splits/shape/scaler；盲进程禁止读取 checkpoint、T、model_specs、旧 Decoder 输出；测试主动尝试读取这些文件失败。Oracle/eval 单独运行，锁后不可更改 blind 文件；任何 hash mismatch 使 evaluate 拒绝。
7. 搜索 synthetic 已知轴，验证 R orthogonality、det component、tie handling、flat/undefined、不按 T 挑 finalist。
8. 模拟中断、resume、已有 hash mismatch、并发 job lock、archive 完整性、原 source file 无写入。测试报告生成不依赖 Lab13 运行状态。
9. Smoke：A3/A7/C1/CR3 的冻结 payload（只用来检查 I/O 和计算），二元及 L 至少各一；不据 smoke recovery 特判算法。最后全部30输入验收。

acceptance.csv 逐项 pass/fail/数值误差/时间/异常，数学或输入验收不过不得进入正式实验。科研假设失败不是工程验收失败，不改标准来“修好”它。

## 14. 分阶段搜索、计算预算与数据切分

默认 source-root 指向原仓库 outputs/ 目录（所以第2节路径在解析时去掉开头的 outputs/），output-root 指向 Lab14 专属 outputs/metric_lab/14_direct_matrix_rotation/。源码从独立 worktree 导入，不用当前工作目录猜数据位置；配置保存两者绝对路径。

默认每波共享同一候选 R 库，先一次估计 features 后让全部 metric 共享，不为数百 metric 重拟合。对需要重新 fit 的 DM-E 单独低成本筛选。预算先 benchmark 本机速度、RAM，再统一调整（不能按模型是否成功调）；默认：

| Fidelity | TRAIN subjects | trials per subject | X / features | local anchors | search |
|---|---|---|---|---|---|
| smoke | 128 | 32 | small basis | 8 | 8 Haar + identity |
| P0 | 512 | 64 | degree1–2 / bank128 | 16 | all pair/subset sweep +64 Haar |
| P1 | 2048 | 128 | degree2–3 / full bank | 32–64 | 128 starts,3 refine; k6 512/5 |
| C | all TRAIN | all or fixed validated cap | degree selected / full bank | 128 | historical S0 |
| D | independent blind VAL-D or declared independent TRAIN-fold estimate | all available | same selected rule, full bank | 128–256 | rerank finalists |

抽样按 subject 均衡，random seed31/73/101；固定 bank pilot 可用预先统一抽取128列，正式必须全 bank，不能只保留有利项目。少数难 case 需要高保真时，报告 diagnostic，不将其与其他模型低保真拼成统一通过。多个 estimates 用相同 CRN/anchor IDs 比较 R。固定 source/data hash；资源不足保留全 denominator。

Oracle/Inference sweep（eval-only）按历史 >=2轴子集逐对 Givens，0,15,30,45,60,75,90°，Q R* 对齐；strict perfect 所有近最优只在0/90，marginal 允许15/75，flat 或 noise indistinguishable 不算 pass；随机 Haar 128 probe，局部不是全局。纯矩阵 blind primary 无须先跑 truth screen。允许在 locked pilot 后用该 screen 做解释及全 panel shortlist；优先直接全指标 cheap Haar 粗搜，避免 Oracle prerequisite。三条候选 lane：Oracle / matched joint / blind-only，分别保留 top12 与每族冠军；若 pure matrix 全部可廉价 refine，直接全部跑。排名使用全30相同配置，不按模型分配算法。盲选候选可用 VAL loss、稳定性、heldout structural reproducibility，不读 T。若按 recovery 开发 shortlist 明确是 posthoc development。

数值搜索：O(k)，signed-permutation invariant；k2 用0..90° dense901/3601 grid+bounded refine；k3/4/6 使用 Haar+Givens decreasing spans 45/15/5/1.5/.5，历史 S0=400/8（k2/3/4）、2000/30（k6）；S1=2000/40、10000/150。使用本地 budget dict，不改旧模块全局常量。identity/PCA/orthogonal ICA 为盲 starts/control 可用；不读 R*。记录 all finalists、loss traces、near-minima separation、evaluation count、convergence。D 独立数据估计器用固定候选 metric 和同 frame，按 D loss 最小选唯一部署解（近似并列预定字典序或盲稳定性）；不可按 T 选。若 D 与 C 的估计对象不同，不能直接判 noise，另作 sensitivity。

## 15. 完整 Pipeline 与每一波的自动保存（核心要求）

每个波次均按相同生命周期执行，不依赖前一波结果文件存在才能启动独立波；共同冻结输入只读。顺序建议 DM-00→A→B→C→D→E→F→G→CONFIRM。A/B 可以在资源允许时并行，任何单独波皆可 resume。先跑 A/B 的 cheap 全 panel pilot，再推进 C/D；E/F 不应因 A/B 一次失败被取消。每波开始前写 hypothesis.md/config manifest/registry diff/expected_jobs；停止时亦必须归档 partial。

    prepare (data-only)
        -> register_wave + preflight_budget
        -> fit/cache on TRAIN
        -> estimator diagnostics on VAL-A
        -> blind shared library / shortlist / search
        -> blind D rerank when available
        -> freeze candidate files + SHA lock
        -> eval_only recovery / oracle / failure diagnosis
        -> report
        -> archive + verify + append ledger + commit/push small report
        -> plan next wave/revision

### 15.1 自动保存是阶段闸门，不是最后手动补写

每个 job 完成原子保存 state/cache、R、loss、trace、status、source/config hashes；每个 stage 更新 expected_jobs 和 status.json（pending/running/ok/invalid/flat/inconclusive/error/budget_exhausted）。任何 crash/interrupt，保留成功 job、错误堆栈、可执行 resume 命令。禁止全部结果留在内存等最后一次写出。

每波结束（成功、部分失败、资源耗尽均执行）：
1. 聚合所有 expected jobs 与实际 rows，缺失补 status 行，不补假数值；核对唯一主键/预期分母/哈希。未锁定的 blind 不能评价，partial lock 只能覆盖明确完成集合并标 partial，后续完整 lock 不覆盖旧 lock。
2. 生成以下 CSV/NPZ/PNG 与 summary.md，自动写入该 run-id。
3. 自动生成 key.zip，包含小型结果表、图、registry、manifest、hypothesis、锁、关键相关矩阵与所有失败记录；大数据/cache/训练 fit 另列 relative path+SHA+size，可选 --include-cache/--include-traces。用 zip testzip/逐项 checksum 验证，写 archive_manifest.json；不要打包原始数据或 checkpoint。
4. append outputs/.../wave_index.jsonl（run-id, parents, start/end UTC, git SHA, source hashes, expected/completed, fixed-best, union diagnostic, missing, archive path/hash, next step）；append-only EXPERIMENT_LOG.md。README_RESULTS.md 从 ledger 及 summary 自动重建，保留全部历史批次与更正（不得只显示最新最高分）。
5. 将小型报告复制到 Lab14 reports/<run-id>/，只提交此 Lab14 源码与允许的小型摘要到独立分支；自动 push（有权限才执行）；记录 commit SHA/remote URL。不能 git add 巨型数组、模型、敏感数据；不能改 README 原协议，不能触碰 Lab13。GitHub 暂不可用则 archive 完成、写 local commit 状态及 retry 命令，不丢实验数据、不因 push 失败假装成功。
6. 只有归档完整性通过（或明确记录失败及本地恢复方案）才进入下一波。每次新 revision 必须使用新 run-id，禁止覆盖失败历史。自动汇报“已完成/失败/剩余、最佳固定配置、各模型失败、下一波依据”，不能只报总成功率。

### 15.2 必须输出的结果

    results/
      acceptance.csv
      source_manifest.csv
      metric_registry.csv
      expected_jobs.csv
      fit_diagnostics.csv           # VAL loss, ESS, convergence, basis, support
      moment_diagnostics.csv        # signed/energy/negative mass/SNR/SE
      subject_feature_reliability.csv
      screen.csv
      oracle_screen.csv
      oracle_global_recovery.csv
      blind_recovery.csv
      deployment_recovery.csv
      fixed_coverage.csv
      per_model_best_diagnostic.csv
      union_coverage_diagnostic.csv
      failure_categories.csv
      family_ablation.csv
      seed_robustness.csv
      runtime_budget.csv
      found_rotations.npz
      recovery_correlations.npz
      supervised_correlations.npz
      oracle_ideal_correlations.npz
      oracle_transfer_correlations.npz
      blind_lock.json
      candidate_lock.json
      algorithm_lock_DM.json        # only if T1 succeeds
      summary.md
    figures/
      all30_fixed_coverage.png
      UT_best_fixed_all30/
      UT_top3_distinct_metrics/
      UT_oracle_vs_blind_same_metric/
      moment_and_coefficient_blocks/
      fit_and_reliability/
      loss_landscape/
      failure_cases/
      seed_stability/

图：真实参数 T 行，Hungarian matched U 列，signed 与 absolute 版本，保存真实数值，不造近单位阵。top3 按 across-seed median MCC，选择最接近 median 的实际结果，列 leakage 和 pass count；标 posthoc，不作部署。四个 W5 困难模型 A8L/A10/A10L/A11L 加 A8、CR3/CR3L、A1/A3/A7 重点诊断。同一 metric 下 identity、supervised、Oracle（适用时）、blind、D deployment 并排。原始 R 与全部匹配关系保存；无 Oracle 矩阵则 NA。跨波累计比较必须是 fixed candidate coverage 与相同分母，不能只列各模型最好结果。

## 16. 失败后如何继续，直到目标或明确边界

每波至少回答：
- 是否存在 T0 固定30/30？是否改善旧18/30 baseline？多少 stable pass，多少 marginal/fail/NA？
- 同一错误方向的盲 loss 是否低于 R*（仅锁后对比）？在独立 D 仍低且大于抽样误差，支持 objective/estimand failure；D 反转则 estimator instability；若 loss 高于 R* 且 optimizer 未收敛，则增搜索。不能仅凭低 loss 断言已全局最优。
- Oracle ideal 是否成功？O-noisy 是否恶化？原 Z vs T-ideal 差异、样本误差与条件平均是否能区分？若真轴参考自身泄漏超阈值，报告 representation ceiling，不改成功定义。
- 是否被少数被试、极端 Y、相关 X、稀有 response bins、near-zero blocks、basis truncation、噪声平方正偏、Z 同源 Y、条件平均影响？做针对数学机制的消融，而非仅改权重。
- 下一批的 hypothesis 必须具体、可证伪、通用，不按模型名分支。

执行路线：
A 失败→B（被试内信息）与 C（显式回归）；C 失败→D（局部估计与噪声纠正）；D 失败→E（直接复杂度/预测）和 F（重复测量、条件分布、测量误差）；有互补性→G 固定融合；每波新增至少一种真正不同的统计信息/结构，而非重复扫 c。优先把 cheap 方法全部跑完，在计算昂贵的 E 上使用候选筛选。可在现有基础上增新 metric/estimator（例如稀疏 tensor decomposition、多视图、kernel conditional moments、非参数 functional ANOVA），先写数学定义和验收，仍只用 ZXY。若一波早期找到 T0，立即冻结候选并进入确认，不要求为完成清单而浪费所有剩余算力；保留未跑项目清单。T1 未过则新 revision 重新完整确认。

停止条件：
- 达到 T1，全部验收/锁/独立 D/自动归档通过，冻结完整算法与可运行 deployment CLI。
- 真实数据/环境/权限/剩余算力阻塞，或一系列合法统计原则均被明确反例否定，保留可恢复进度并报告，不得伪造成功。禁止无限无反馈任务、擅自收费、改变目标、悄悄放宽标准。
- 未达目标且仍有合理可行路线、预算允许，就继续迭代，至少完成 A/B/C/D 的核心配置与 E/F 的可执行基础版（未因提前达到 T1 而停止时）。任何无法运行的支线说明原因，不能把计划写成已完成。

不可识别性边界：即使已知 f，某些真实参数化和旋转后的参数化可能同样可解释观测、后者甚至更简单。没有一般性定理保证任意真实参数都可盲恢复。成功只能针对预定面板及明确假设；不能通过改变生成模型或利用已知参数名称来挽救结果。

## 17. Agent 的启动与 CLI 合同

以下命令是**要求实现的接口，不是已经存在的可运行代码**。从独立 worktree repo root 使用 py11；所有路径用绝对 source-root/output-root，默认只读 source root。不要对原仓库执行 git pull。Agent 先确认 git worktree list、磁盘、环境、文件及现有 Lab13 并行资源；建立 START_HERE.md 记录实际命令。

    python -m unittest discover -s metric_lab/14_direct_matrix_rotation/tests -v
    python metric_lab/14_direct_matrix_rotation/run.py prepare --source-root "<frozen outputs>" --output-root "<Lab14 outputs>"
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave DM-A --run-id DMA_smoke --phase smoke --jobs 2
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave DM-A --run-id DMA01 --phase all --jobs 2
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave DM-B --run-id DMB01 --phase all --jobs 2
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave DM-C --run-id DMC01 --phase all --jobs 2
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave DM-D --run-id DMD01 --phase all --jobs 2
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave DM-E --run-id DME01 --phase all --jobs 2
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave DM-F --run-id DMF01 --phase all --jobs 2
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave DM-G --run-id DMG01 --phase all --jobs 2
    python metric_lab/14_direct_matrix_rotation/run_all.py --wave CONFIRM --run-id DMconfirm01 --lock-from "<fixed candidate lock>" --seeds 31 73 101 --search-seeds 31 73 101 --budget S0 --jobs 2
    python metric_lab/14_direct_matrix_rotation/collect.py --run-id DMA01 --verify

smoke 与正式运行必须分别使用不同 cache key/fidelity 或不同 run-id（推荐 DMA_smoke），不能用低保真缓存冒充全量。支持 --source-root --output-root --run-id --wave --phase --stage --model --frame --estimator --metric --seeds --search-seeds --budget --jobs --memory-gb --resume --dry-run --lock-from --no-push。各命令共享实际已冻结 path config；dry-run 输出预计 jobs/成本/占用，--resume 不重复已验收 job。--phase all 自动包含 lock/evaluate/report/archive；--phase blind 不读真值；--phase evaluate 仅在锁后；--phase archive 即使 partial 也可执行；--wave auto 从 ledger 读取下一步，在预算内按 Section16 继续，不需要每波人工写新的运行命令。agent 不得在实现前声称命令运行成功。

最终交接必须包括：实际 branch/commit/运行命令、冻结数据来源、所有波次的状态与归档、最佳固定规则的完整公式、30个模型逐项结果、multi-seed/D 结果、未完成项、与 Lab12/13 可比与不可比之处、科学解释及不确定性。主 README 保留原协议，执行日志自动追加。**所有工作以实际已观测 Z、X、Y 为起点，Decoder 永远不参与主盲旋转。**
