# Metric Lab 13 — Wave 4-2 / Wave 6: Sobol、Functional ANOVA 与正交函数展开旋转

**状态：执行协议（尚未实现、尚未运行）。** 本文是交给下一位 AI coding/research agent 的完整工作说明。读完后应当实现代码、运行验收、完成实验、根据失败诊断继续开发后续批次，并输出可复现结果。不要只写概念说明或在第一轮失败后结束。不要承诺一定能找到数学上不存在的通用指标；成功必须由下述固定标准判定。

## 0. 目标与历史证据

给定冻结的 NP Decoder d(Z,X)，在不使用真值 T 和生成函数 f 的实际盲搜中，寻找一个正交矩阵 R，使 U=RV 的函数结构最简单，并使 U 的各轴恢复 T（允许符号、排列变化）。V=Z 或全体被试边际标准化后的 Z。这个实验把简单性从局部微分结构切换到**全局/局部有限幅度的函数输出方差结构**，优先使用黑箱函数求值、Sobol/functional ANOVA、正交展开和有限差分；主路线不计算任何梯度或 Hessian。

先读以下源码及文档（以当前仓库和冻结输出为准，不凭 README 中可能过期的生成参数手写真值）：

- [项目总览](../../docs/00_project_flow/wave4-2/总览.md)
- [Lab 12](../12_functional_structure/README.md) 与 [第五波协议](../../docs/00_project_flow/wave4-2/05_fifth_wave_README.md)
- [Lab 11](../11_a_series_w4/README.md)、[Lab 10](../10_wave4_2_fourth_wave/README.md)
- [模型接口](../../models/src/modrot4/model_specs.py)、[A 系列实际实现](../../models/src/modrot4/a_series.py)
- [冻结 Decoder 接口](../07_unified_benchmark/wave4_2/surfaces.py)
- [盲输入接口](../08_wave4_2_second_wave/wave2/blind_inputs.py)、[恢复评价](../08_wave4_2_second_wave/wave2/evaluate_recovery.py)、[正交优化器](../08_wave4_2_second_wave/wave2/optimizers.py)
- Lab 12 的 io_adapter.py / oracle_surface.py / run.py / collect.py。

已知结果（W5pilot_key.zip 原始 oracle_rank、oracle_recovery、blind_recovery、coverage 表，积分/搜索种子均为31）：

| 结果 | 数值 |
|---|---:|
| W5 指标总数（含历史） | 1086 |
| 30/30 Oracle 局部 Perfect | 35 |
| 30/30 Oracle 局部至少 Marginal | 38 |
| 30/30 Oracle 全局实用恢复 | 7个不同指标、12个 metric×frame 配置 |
| 最佳固定实际盲旋转 | CTRL.RWGL / s9，18/30 |
| 事后所有75个配置的成功并集 | 26/30 |
| 所有配置均失败 | A8L、A10、A10L、A11L |

L03|SL0.UXUU.e0.01 在两个 frame 下均有30/30 Oracle 实用恢复，但实际盲搜远未达到30/30。该 pilot 不是独立确认，不证明真实坐标严格全局唯一，也不证明 Gap 2 仅由求导误差导致。Sobol 路线必须重新检验 Gap 1、2、3，而不是预设一定比 Hessian 优越。A1/A7 同一刺激轴、A3 乘法、A8/A10 多线性乘积、A10 截距、CPT 固定题库等是诊断动机，不是用来制定各模型专属指标的理由。

## 1. 不得改变的结构（硬性约束）

### 1.1 Test beds、Stage A 和数据冻结

主面板固定30个：

    C1 C2 C3 CR3 CR4 CR5 C1L C2L C3L CR3L CR4L CR5L
    A1 A2 A3 A6 A7 A8 A9 A10 A11 A1L A2L A3L A6L A7L A8L A9L A10L A11L

15个基础函数族各两种 observation mechanism。A4/A4L 已因结构不可识别删除；A5/A5L 不在已冻结的 Lab11 A18 面板内，不准用其替换难例，亦不准计入成功分母。今后如已通过原有 Stage A，可单独声明扩展面板，仍必须保留原30个完整结果。

- 不得改模型公式、输入维数、参数维数、参数分布或范围、X 设计、固定题库、生成种子、试次数、被试数、噪声机制、choice/logit 定义。
- 不得重新挑选或训练 NP、修改 beta、latent_dim、decoder、encoder、S7 gate 或根据 T 挑选更好的 checkpoint。沿用原12模型最初冻结的合格运行及 A18 的 selected_runs。现存 S7/S8/S8_2 仅作为既有输入和评价参考。
- 不得重分 train/validation/test，不得为提高覆盖率删除任何模型/难例/种子/失败指标。不得修改 T 的定义以使某种参数化更容易恢复；T 标准化只用于明确的 Oracle 坐标和评价，不改变原始数据。
- 允许训练对冻结 Decoder 的**代理函数**（PCE、样条、RBF 等），但其训练目标必须是 D1 decoder 输出，或另行声明的 D0 observed Y；不得更新 NP 参数，不得以 T/R* 为训练目标或选超参数。
- 读取旧结果但只写新目录。不得修改 Lab01–12、models、nn、历史文档内容、历史输出或锁文件。若发现旧模块 bug，记录并在 Lab13 内做适配/修复，不偷偷修改旧实验。

优先读取：

    outputs/metric_lab/08_wave4_2_second_wave/W2r1/blind_payload/<toy>.npz
    outputs/metric_lab/08_wave4_2_second_wave/W2r1/eval_only/<toy>.npz
    outputs/metric_lab/11_a_series_w4/A18r1/payload/<toy>.npz
    outputs/metric_lab/11_a_series_w4/A18r1/eval_only/<toy>.npz

复用 Lab12 io_adapter 的读取/哈希检查逻辑。缺少原12模型 payload 时按原适配器导出到 Lab13；缺少 A18 payload 时按冻结 selected_runs 在新目录导出同一内容，不重训。记录 dataset/checkpoint/latent/payload/eval/splits 的 SHA256，检查当前 checkpoint 与 manifest 一致。历史数据路径不可用时报告具体缺文件，不生成替代数据。冻结代码依赖与环境版本。

### 1.2 数学变换固定

列向量约定：

    V = Z                                     (s9)
    V = diag(sd_all)^(-1)(Z-mean_all)           (s9_2)
    U = R V, R R^T=I
    d_R(u,x)=d(mean+diag(sd) R^T u,x)           (s9_2)

原始 s9 的 mean=0, sd=1。s9_2 沿用全体 Z 的 ddof=0 统计量；不是白化。新的方法可以在固定的原点平移后估计函数（平移不是优化变量），但必须可逆且记录，不改变上述输出 U 的定义。禁止同时优化 scale、shear、非线性变换、额外维度、丢弃轴或事后按 T 进行修正。每个 R 必须通过正交误差检查（float64 Frobenius <1e-8）。

### 1.3 真值隔离与统一性

blind 进程只接收 {Z,X,Y,subject IDs,splits,输入输出 scaler,frozen checkpoint,blind metadata}。不能读取 T、真实 f、S8/S9 的监督结果、模型公式、oracle cache、oracle score、recovery 表、按模型定义的真实参数范围或任何真值派生权重。模型名只用于文件索引与任务调度；指标不得按名字、k/p 特定组合、生成函数类别硬编码行为。输入维度、X 是否为固定 bank、样本量、盲估计的函数方差/拟合质量等可用于统一的数学规则。

所有候选必须由**同一份注册表、同一个函数实现、同一组固定超参数或同一个预先定义的盲自适应规则**适用于全部30个模型。允许开发阶段根据跨整个面板的真值评价筛选候选，明确称 development；不允许在数值搜索时使用真值，也不允许将每个模型各自最好的指标拼成所谓通用算法。禁止将 T、R* 或 recovery 标签用于训练 learned optimizer/metric selector。若开发盲自适应选择器，只允许使用预测验证误差、估计可靠性、loss landscape、跨种子稳定性等盲信号，固定公式且独立锁定。

使用独立入口 oracle / prepare_eval / evaluate 和 blind / infer / search；路径白名单或 audit hook，测试任何试图读取 eval_only、oracle、S1真值、S8/S9 监督文件的访问均失败。盲模块不得 import oracle_surface 或 model_specs。先完成并哈希全部预期 blind 结果，再读取真值做恢复评价；评价进程可读已锁定 blind 文件，但不可反写旋转。每批新候选重新注册、冻结、编号，不覆盖旧批。

## 2. 成功标准、三个 Gap 与最终目标

沿用 Lab05/11/12：

- T×U Pearson 相关矩阵，Hungarian matching 最大化绝对相关之和。
- MCC = 平均 matched |r|；MCC_min = 最小 matched |r|；leak_max = 所有未匹配 cell 的最大 |r|。
- TEST 被试评价；supervised_MCC 采用同 frame 的冻结 TRAIN-fit R*。
- 实际 pass：MCC >= supervised_MCC - .05，且 leak_max < .2（C1/C2/C3/A2/A6/A9及L版）或 < .3（CR及其余A及L版）。同时报告所有模型统一 .2/.3 阈值和更严的 gap .02，仅作诊断，不改变主通过判定。
- Oracle ideal：在 TRAIN 标准化的真实 T 上进行 O(k) 搜索，然后用 TEST T 计算 ideal MCC>=.95、leak<.2；再将 Oracle 相对旋转 Q 转移到监督对齐的 Z（Q R*），满足对应 Lab05 pass 才算 practical。保存 ideal 和 transfer 的完整相关矩阵。signed-permutation distance 采用历史公式，另报 max off-axis angle/匹配后的 R。
- Gap 1：解析函数上同一指标的局部和实际全局数值恢复。局部成功不等于全局唯一。Gap 2：在匹配的坐标、测度下 Oracle 和 Inferred 的曲线、损失排序、最优方向是否一致。Gap 3：仅使用盲输入求得的 R 的实际恢复。**不把 Oracle 成功作为进入盲搜的必要条件。**

目标 T0：在主面板30/30 的单种子开发 pilot 上找到至少一个固定配置；目标 T1（真正要争取的）：同一配置或同一预注册盲决策规则，在30个模型、3积分种子×3搜索种子上全部通过（270/270），并且独立高保真 D 缓存选出的部署解30/30通过。不能从9个种子中按 T 挑最好。所有30个模型必须计入分母，包括无定义/平坦/资源不足/未完成。还需报告每次的绝对质量；不要以平均 MCC 掩盖漏轴。T1 是当前30个模型的稳健覆盖，不是任意生成函数的数学保证或独立新模型泛化。独立新模型、全新 NP 训练、预注册 held-out families 是后续另立协议，不改本次数据。

## 3. 数学定义：Sobol 不是在任意相关输入上都有效

令 V 在固定 base frame，X 采用独立于 latent 的干预参考测度（与实际联合分布是否相同必须注明）。Y_R=f_R(U,X) 是 deterministic eta（B: logit，C: original units），另行比较 YP=sigmoid(eta)（只对 B）。严禁直接对一次随机 Bernoulli 样本求 Sobol 当成函数结构；D0 先估计条件均值或 logit。

当 U 和 X 分块的输入相互独立时：

    f(w) = f_empty + sum_{A nonempty} f_A(w_A)
    C(A) = Var(E[f|W_A])
    V_A = C(A) - sum_{B proper subset A} V_B
    Var(f) = sum_{A nonempty} V_A
    S_A = V_A / Var(f)

V_A 是纯集合 ANOVA 能量；T_i=sum_{A contains i}V_A；T_ij=sum_{A contains i,j}V_A 是总交互（superset importance），不是纯二阶项。对 latent 结构优先以所有包含至少一个 U 的方差 V_lat=sum_{A:A∩U nonempty}V_A 归一化。另保存 Var(Y) 归一化版本作敏感性。输出均值、仅 X 主效应和纯 X 交互不应淹没个体差异。V_lat=0 则目标无信息；记录 undefined/flat，不能返回“完美稀疏”。

固定 X 时做 U 的条件 ANOVA；X 是完整观测行，不需要是连续分布。对于 U 独立于完整 X 行，定义：

    E_A(x) = Var_U component f_A(U_A;x), A subset U, A nonempty
    E_A^cond = E_X E_A(x)
    E_A^mean = V_A of m(U)=E_X f(U,X)
    E_A^mod  = E_A^cond-E_A^mean
    E_A^cond = E_A^mean+E_A^mod

这是把 X 作为一个 categorical/block 输入的 functional ANOVA；E_A^mod 描述 U 作用随 X 变化的部分。它既包含某参数的刺激依赖，又保留 stimulus-independent intercept 的 E_A^mean。不要把 X 的每一行误称独立 X 维度。对非固定、经数据/设计元数据验证独立的 X 各列，另可做完整 U+X 维度 ANOVA；固定 bank 必须整行采样，禁止独立拼接 gain/loss/p 生成新试题。

### 3.1 参考测度协议（每个 measure 独立候选，不混成同一个 estimand）

Sobol 的关键风险：独立非高斯参数经旋转一般不独立；如果每个 R 都假定其边际独立，会改变联合测度。所有测度名称、定义、支持、抽样、尺度和目的必须记录。不得将相异测度的 Sobol 曲线当作同一真值。

| ID | 定义 | 用途/限制 |
|---|---|---|
| M01-G | 在 V 的固定中心 c 附近，以 sigma^2 I 各向同性 Gaussian；U=centered R(V-c)，每次取相同独立 N(0,sigma^2) 的 U 样本 | Decoder 主路线；所有 R 下 V 的参考联合律相同。sigma 从 TRAIN V 的 pooled variance 得到，乘预定 .5/1/1.5。记录外推比例；绝不是把实际经验分布假装成高斯 |
| M02-LU | 固定 base-frame 局部锚点 a，U 的扰动独立 Uniform(-h,h)，V=a+R^T delta；h 预先固定 | Oracle 与 Decoder 的共同无导数支持安全路线；局部独立 ANOVA，盒子随 R 转动，故是方向性干预复杂度而非固定联合分布的全局 Sobol |
| M03-LG | 同 M02，但每轴独立对称截断高斯（±h），固定分布；局部 | 幅度/中心敏感性，非严格旋转不变联合律 |
| M04-P | 在每个 R 的 TRAIN U 边际上拟合/抽样独立经验边际，再 R^T 变回 V | 只作为独立干预的敏感性；物理联合律随 R 改变，必须报告 support violation，不用其低 loss 独立声称更简单 |
| M05-E | 保持实际经验联合分布不变，使用 held-out conditional expectation / dependent-input functional ANOVA 或层级正交投影 | 拓展路线；普通 Sobol 独立方差分解不再适用。实现可靠的 dependent 分解并验证前仅报告 conditional prediction / residual scores，不冒称经典 Sobol |

**先实现 M01-G（Decoder）和 M02-LU（两臂）。** M03、M04、M05 是后续必需探索的独立分支，而不是首轮全部组合的前置条件。

Oracle 必须调用已注册 get_spec(model).logit 或 Lab12 通过实际源公式数值验证的端口。按当前实际物理 T 支持（含 A8 c 下界、A10/A11 实际 ranges、CPT prior、所有 A 变换）确定合法域。在 TRAIN 标准化 T 中取锚点和半径。对矩形支持，用 d(a)=到最近边界的最小标准化坐标距离，h <= .95*d(a)/sqrt(k) 保证任意 R 下整个独立扰动盒均合法；无界轴不限制该方向，额外限制最大扰动幅度。非矩形支持必须证明或保守计算内接球；不能仅对本次抽样恰好合法就宣称全盒合法。预注册 h=min(h_target,.95*d/sqrt(k))，h_target=.25/.5/1 in standardized units。过小半径与边界锚点不能按 T 恢复结果删掉，报告锚点数、h 分布、可辨识性和低能量比例；可采用统一的最小半径有效性规则，保留失败分母。未限定支持的连续轴也使用同样的目标半径，避免因模型类型挑测度。

Decoder 使用 TRAIN Z 锚点，h_target 按 pooled SD 缩放，预先固定。估计 kNN/训练分位数/Mahalanobis 外推诊断，不用真值 T；若统一信任域规则要求缩小 h，必须在旋转前固定且独立标注。Oracle/Decoder 可以使用相同 TRAIN subject IDs 和 X panel，比较标准化尺度的同目标 h；实际裁剪半径不同要报告。这是桥接近似，不是严格相同函数分布。可在 eval-only 使用 R* / affine bridge 诊断，不得把它交给盲代码。

禁止在每个 R 上丢弃非法样本、clip T 到边界或重新抽样直到合法后继续称为独立 Sobol。禁止无限高斯真值调用跨出合法参数支持。M01-G 的 Oracle 仅在真正支持全高斯的源函数上可直接计算；其他模型记 NOT_APPLICABLE，不允许以该路线声称30/30 exact Oracle。可构建 on-support 拟合的多项式代理并在高斯下分析，但标记 O-surrogate-extension，不是直接真值 Oracle；另报告 off-support 比例与实际支持上的预测质量。M04 若不能保证全乘积支持，则相应 Oracle 配置无效。

### 3.2 条件 X 面板

- 随机设计：从 TRAIN 被试按被试均衡抽取完整 X 行；固定共同 panel，独立 integration seed。初期32行，后128/256，避免仅某类刺激。仅在原设计确实独立时按列 pick-freeze，检查经验列依赖与设计元数据。
- 固定 bank：全部500行保留，批处理；允许计算成本预筛使用预先随机无放回的64/128行，最终复评必须全bank（明确低/高保真），不按模型结果删 trial。
- 可添加 X 分组：仅由 X 盲聚类（kmeans K=4/8/16、固定 seed、standardized X；按样本比例或组等权），对每组用**完全相同**的 Sobol loss 并聚合。禁止手工为 CPT 设 Gain-only 等专用规则；组为空/极少样本按统一规则处理。
- 每个 rotation 的所有指标复用同一组随机数（CRN），相同 seed/measure/frame 不重新抽样。不同 integration seeds、search seeds、验证 D seeds 必须独立。

## 4. 估计器（实际需要实现的代码，不只是调用 SALib）

### E01: 直接 pick-freeze / Jansen / Saltelli（无梯度 reference）

使用 scrambled Sobol QMC 或独立 MC 的 A、B 矩阵（联合 2d 维低差异序列，独立随机化 seeds，base2 n；不要取同一低差异矩阵的两半冒充独立）。对 S 子集构造 A_S B_-S，固定 A 在 S 上。估计 C(S) = Cov(f(A), f(A_S B_-S))，用独立样本均值或明示交叉拟合中心化减少偏差；Jansen total T_S=E[(f(A)-f(A_-S B_S))^2]/2。多个 estimator 对照，分别记录 raw 与稳健版本。

条件 X arm 使用同一 X 行比较所有 f(A,x)、f(B,x)、hybrid，按 x 缓存各列输出；m(U) 由同一完整 X panel 求平均。求所有 2^k-1 子集（k<=6 最多63）可通过 Mobius inversion 得纯 ANOVA、total 和 superset；仅一二阶筛选时使用 singleton/pair/co-singleton/co-pair 的最小集合。Total interaction pair 可用 inclusion-exclusion 的 C(complement)，或所有含 i,j 纯成分之和；写明公式并与已知多项式验证。完整 U+X 维数较大时优先 PCE、低阶与 total estimators，不暴力 2^(k+p) 全子集求值。

有限样本估计可能负值；不得直接把所有负值置0后宣称恢复了真实稀疏性。保存 raw C、raw V、负质量比例、闭合误差、跨 QMC replicate 方差。可实现 nonnegative simplex projection（方差非负、总和等于估计总方差），只作为独立 estimator ID；若 raw 负质量占 total >.05 或 closure relative >.05，标为不可靠并增加样本后再判；阈值为工程验收，不是通过阈值的修改。最终报告 projection 改变了多少能量、哪类指标对其敏感。可用 crossfit unbiased product 估计平方投影减少正偏，不允许事后删除不利 replicate。

计算成本关键：直接 Sobol 在每个 R 上重跑黑箱，不能用于上千指标各自无缓存全量优化。一次 R 求值得到全套 ANOVA features；先用公共旋转库筛选，共享该次求值，再给少量候选做真值无关搜索/独立验证。直接估计优先验证 PCE 与选出的少数候选，不要求先对所有指标暴力搜索。实现 chunked batch predict、torch.inference_mode、CPU/GPU 选择、计数 forward rows 与 walltime、cache key 含 R/measure/seed/fidelity/channel/estimator/source hash。R 缓存不能以四舍五入过粗导致不同方向误共用。

### E02: Conditional Hermite PCE（首选高效引擎）

对 M01-G，取标准 Gaussian w=(V-c)/sigma（标量 sigma，不可偷偷按每轴白化）；orthonormal probabilists' Hermite h_n=He_n/sqrt(n!)。拟合/投影：

    d(c+sigma*w,x) ≈ sum_{|alpha|<=D} c_alpha(x) H_alpha(w)
    H_alpha(w)=prod_i h_{alpha_i}(w_i)

D=2,3,4,5（D=6 后续）；k=6,D=5 有462个含常数项；D=6有924。系数矩阵 C 的列按完整 X 行/固定 basis 编号。Fitting options：
- projection：QMC/Gaussian quadrature 下求 E[d H_alpha]；使用独立 replicate 或交叉投影检查高阶系数噪声。
- regression：TRAIN w 样本 ridge/lstsq，同一设计矩阵同时拟合所有 X 输出，正交 basis 在理想测度下归一。lambda = 0,1e-8,1e-6,1e-4,1e-2（目标 mean squared error+lambda*coefficient norm，常数不罚）；记录条件数。
- surrogate selection 只用独立 VAL w/X 输出的预测误差、Sobol feature agreement（直接 estimator，无 T）、degree/budget。不得看 UT 挑 degree/lambda。所有固定 degree/λ 也可作为 development 候选，但需以相同配置跨30模型比较。

Hermite 按总阶数的空间在 O(k) 下封闭。把各阶系数写为 normalized symmetric tensor 或使用等价多项式代换和归一转换：

    f_R(u,x)=f(R^T u,x)
    c'_alpha(x) = coefficients of H_alpha(u) after substitution

实现精确的同阶 rotation operator（Gaussian isotropic frame）；不可把系数平方矩阵直接旋转，不可将不同阶混起来，不可用普通 monomial 的 L2 范数冒充 Hermite 能量。利用 multinomial multiplicity / factorial normalisation，验证每阶 sum c^2 在 R 下不变（相对误差 <1e-8）、直接函数预测一致（<1e-8 synthetic）、R^-1 回转恢复、符号与排列等变。高维时按阶缓存 representation、用 Givens plane 更新或稀疏多项式代换加速。避免为每次 R 重新训练 PCE。缓存 M_d=E_X[c_d c_d^T]、均值系数与条件系数；需要逐 X 矩阵时保留完整 C；明确哪个 feature 可从矩得到、哪个必须保留逐列 C。

对旋转后的 c'_alpha，纯 Sobol V_A=sum_{supp(alpha)=A} c'^2，total/superset 用集合包含聚合。条件 X 能量取各 x 的平方后平均；m(U) 的系数是 E_X c_alpha，E_A^mod 是 across-X coefficient variance，天然闭合。Gaussian frame 下任意 R 不改变总方差，预计算同一参考函数即可对上千指标快速筛选。

### E03: 局部 Legendre PCE（M02/M03，合法支持）

Uniform(-h,h) 用正交归一 Legendre basis；截断 Gaussian 用对指定权重 QR/Stieltjes 构建正交多项式。每锚点拟合一个 base-frame 局部多项式，训练点必须位于包含所有旋转盒的合法区域（M02 的外接球），独立 VAL 包括多角度合法点。多项式函数可精确做坐标代换，但 **Legendre product basis 不具有 Gaussian 的按阶正交旋转封闭性**；旋转后需重新转换为固定 product orthonormal basis（包括跨阶项），不能复用 Hermite 的能量守恒假设。可先把拟合系数转 monomial，代换 R^T，再转回 Legendre（固定总阶≤D）。或对旋转后的局部 polynomial 直接在共同 QMC 点求值和投影，不再调用 Decoder。记录参考律随 R 转动导致的总方差变化。主目标中报告 normalized sparsity 和 anchored fixed-denominator sensitivity，防止目标通过降低总方差而获益。

局部拟合可选在 rotation-invariant 的内接球采样（非独立，但用于拟合函数而非直接计算 Sobol），随后对目标 product cube 投影。不得把球分布当成独立 Legendre 测度。跨锚点保持固定半径/权重规则，按局部块能量或等权聚合，同时记录低方差锚点。Oracle 直接求值 E01 是 E03 的基准，不把 surrogate 结果叫 exact Oracle。

### E04: X basis expansion（对随机独立 X）

对于经验证独立的 X 列，用真实参考边际或预先固定的经验正交多项式 basis，D_X=1,2,3，总阶 cap 3/4/5。可拟合 tensor product c_(alpha,beta)，用同阶 Hermite 旋转 latent 部分；X basis 不旋转。对于固定 bank、相关 X 或 X 支持不适合分列时，用条件 c_alpha(x) 或完整 X 行上经验正交的 feature basis（PCA/SVD on X features，rank=8/16/32；仅盲 X），不宣称各 X 列独立 Sobol。保留常数 basis，计算系数的 mean 与 modulation 方差。用固定 X basis 的系数结构提供比逐 trial 更稳定的角色分工指标。每次 basis fit 只用 TRAIN X，固定不随 R 变化。

### E05: D0/D1 代理及无导数直接函数差分（第二批）

- D1：对冻结 d 的函数值拟合 RBF、tensor spline/GAM、polynomial ridge、random Fourier features；D0：由 TRAIN observed (Z,X,Y) 拟合条件期望（B 用 Bernoulli logistic/probability，C 用 regression），与 D1 严格分开。D0 的 logit(E[Y|Z,X]) 不等于真实参数条件均值的 logit；不得当作无偏 f。
- 对其输出用 E01/E02/E03 求 Sobol；按独立 VAL loss 及 direct Sobol 可靠性选模型，不用 T。已知高阶导数不稳定，此处只要求输出逼近。
- 有限幅度 self-linearity：对固定 base anchor a、方向 r_i=R 第i行，h=.25/.5/1 scaled，计算 d(a+h r_i,x)-2d(a,x)+d(a-h r_i,x)，以及四点 mixed contrast。以 squared finite contrast 构造 self/mixed block，不除以趋近零的 h；这不是严格 Sobol，而是 derivative-free structural comparator，独立注册。支持边界同 M02。
- 对条件均值函数 m(U) 及 d-m 的 contrasts 分开评估，保留截距信息。

## 5. 统一 Feature API（先实现数学对象，再生成指标）

每个 estimator / measure / frame / channel / seed / rotation 产生统一 FeatureSet，含 value、defined、reliability、normalizer、scope、metadata。不得为某 metric 重算函数。设 k 为 latent 维数，p 为合法独立 X 维数或 X-basis 数，m 为完整 trial 数。所有 block 的非负能量含义明确。

| Block ID | 数学对象/形状 | 含义 |
|---|---|---|
| MAIN | V_{i}, k | 主效应 |
| TOTAL | T_i, k | 总参与度 |
| UU2 | V_{ij}, unique i<j | 纯二阶交互 |
| UUT | T_ij, unique i<j | 总参数交互 |
| UX2 / UXT | V_{i,x_j} / total superset, k×p | 仅独立 X |
| UUX3 / UXX3 | pure third-order, unique latent/stim pairs | 仅独立 X |
| UUXT / UXXT | total superset counterpart | 仅独立 X |
| UUU3 / UUUT | pure / total third-order latent | 三轴交互 |
| FULL | V_A for A∩U nonempty | 全部纯 ANOVA 结构 |
| ORDER | sum_{|A∩U|=r} V_A, r=1..k | latent effective dimension |
| CMAIN / CTOTAL | V_i(x), T_i(x), k×m | 条件 X |
| CUU / CUUT | V_ij(x), T_ij(x), pair×m | 条件交互 |
| CFULL | V_A(x), nonempty A×m | 完整条件能量 |
| MMAIN / XMAIN | E_i^mean / E_i^mod, k | 平均作用/刺激调节 |
| MALL / XALL | E_A^mean / E_A^mod, all subsets | 均值/调节完整 ANOVA |
| MODROLE | [E_i^mean,E_i^mod], k×2 | 角色区分 |
| XGROUP | conditional energy by blind X clusters | 组间结构 |
| PCEALL | coefficient energy for alpha_U!=0 | 全部 latent polynomial terms |
| PCEDEG | summed coeff energy by total latent degree | 阶数分布 |
| LIN | energy of supp(alpha)={i}, alpha_i=1 | 单变量线性主效应 |
| NLM | energy of supp(alpha)={i}, alpha_i>=2 | 单变量非线性主效应 |
| SELF | sum_{alpha_i>=2} energy, k | 含其他轴在内的自身非线性 |
| MLIN | sum energy with all active latent exponents =1 | 多线性项（允许必要乘法） |
| NONMLIN | sum energy with any latent exponent>=2 | 至少一轴自身非线性 |
| MIX | energy with |supp(alpha)|>=2 | 所有跨参数项 |
| POWPAIR | sum_{alpha_i>=2,alpha_j>=1} energy, k×k offdiag | 非线性×其他参数 |
| PROFILE | [linear main, nonlinear main, multilinear mixed involvement, nonlinear mixed involvement] by axis | 函数作用类型 |
| COUPLING | per-axis coeff/basis-channel energy | 参数与 X 基函数耦合 |
| DIFFSELF / DIFFMIX | finite-contrast squared blocks | 无导数对照 |

注意 SELF、TOTAL、superset 等可以重复计数同一个 ANOVA term，不可宣称各项和等于总方差；必须记录 normalizer（block sum 或独立的 V_lat）及区别。所有对角不适用的 pair 项使用 unique upper triangle，不填假零影响稀疏度。FULL/CFULL 可包含高阶 X-block 交互，以 X 整行 categorical 模式定义；独立列 FULL 必须单独 ID。只有 PCE 的线性/非线性分解依赖指定正交 basis，不能把普通 Sobol 主效应直接等同于线性。E01 若需线性部分，可估计每轴 E[f phi_1(U_i)]^2，并用独立估计检查误差；高阶 total SELF 需要 PCE 或等价投影，缺失则 NA。

## 6. 指标库：全部计划指标及自动注册规则

不手写数百个重复函数。实现 metrics/scalars.py、features.py、registry.py、fusion.py；registry.json/CSV 包含稳定 ID、公式、feature 依赖、测度、normalization、超参数、expected symmetry、是否 control、适用 estimator、是否组合。运行时打印实际生成条目数量与 NA 数量。上一轮讨论的约720项是规模设想；本协议以下列**明确笛卡尔组合**为准，不虚报固定条目数。先构建 atomic metrics，再有计划组合，去重（含完全相同的 singleton/零权重情形），不得只留下好结果。

### 6.1 Scalar sparse recipes（所有 loss 越小越简单）

对能量向量 e>=0，q=e/sum e，n=有效 cell 数。若全零块，单独目标 flat/undefined；融合中仅按统一预定义缺失/零块规则处理。实现：

| Code | 公式 | 超参数 |
|---|---|---|
| S0 | mean(q/(q+c/n)) | c=.003,.01,.03,.1,.3 |
| S1 | mean(1-exp(-q/(c/n))) | c=.01,.03,.1 |
| S2 | sum q^p / n^(1-p) | p=.1,.25,.5 |
| S3 | (L1/L2-1)/(sqrt(n)-1) | Hoyer complement；n=1 constant |
| S4 | -sum q log(q)/log(n) | entropy；n=1 constant |
| S5 | sum smallest n-r entries q | r=1,ceil(.25n),ceil(.5n) |
| S6 | log(1+q/(c/n)) 的归一化均值，以 uniform q 时的值为分母 | c=.01,.1 |
| S7 | 多尺度 S0，log-uniform c∈[.003,.3]，固定9点 | 无 |
| S8 | proportion(q>c/n) | c=.01,.03,.1；仅诊断或 derivative-free search |

所有数值处理固定 eps，以 block scale 相对阈值判 active，计算 q log q 的零项为0；n=1、全零、无效分别测试。标量 S8 的硬阈值不适合梯度优化。对 subset target 需要用全体 latent energy 归一化时，明确使用 v=e_target/V_lat，**不能再把该子集归一成总和1**；支持 share 或 soft support 的总量才可区分零 self-curvature 与微弱但非零 self-curvature。

### 6.2 S-series: Sobol structural sparsity

对 MAIN、TOTAL、UU2、UUT、UX2、UXT、UUU3、UUUT、UUX3、UUXT、UXX3、UXXT、FULL、MALL、XALL、CFULL、CUU、CUUT：
- GLOBAL：各适用 block × 上述所有 scalar recipes（S8 标诊断）；统一 block normalizer。
- 对 UX2/UXT/CMAIN/CTOTAL/CUU/CUUT/CFULL/COUPLING：ROW、COL × 权重指数 a∈{0,.5,1} × S0(c=.01,.03,.1)、S2(.1,.25,.5)、S3/S4/S5(r=1)；row loss= sum_j mass_j^a sparse(e_j)/sum mass_j^a。排除不含任何作用的行/列；记录 active count，禁止靠把弱行误判为零改善结果。
- BLOCK-FUSE：UX2+UU2、UXT+UUT、XALL+MALL、CMAIN+CUU、CTOTAL+CUUT、FULL+SELF、CMAIN+SELF、COUPLING+SELF，按 weights .25/.5/.75，S0(.03)、S2(.25)、S3 共3种标量结构；不存在的 block 不得伪造。
- ORDER：惩罚 sum_{|A∩U|>=2} V_A/V_lat；>=3；mean latent order sum r V_r/V_lat；excess order sum (r-1)^p V_r/V_lat, p=1,2；按 r 分开 Soft-L0 与 entropy；另保留高阶与低阶各自分块稀疏性。**交互少不是必然真值正确**，这些只是候选。
- ROLE：对 MODROLE、MMAIN/XMAIN、XGROUP 的 row/col/global sparsity；条件间相同参数作用 pattern 的 Hoyer/entropy；等权或能量权重 a=0,.5,1。
- NONDOM：联合 row/global，lambda=.25,.5,.75；比较是否发生像 B08 的能量重新分配。分别报告每行权重与 row loss，不只总 loss。

### 6.3 C-series: 条件 Sobol（X 为完整观测行）

直接对每个 x 的 U ANOVA 后再聚合：
- C01: E_X sparse(V_i(x)) 与 sparse(E_X V_i(x))，两者不同；各 S0/S2/S3/S4。
- C02: E_X sparse(T_i(x))，同上。
- C03: E_X sparse(V_ij(x))，与全局 pure UU2 的区别。
- C04: E_X sparse(T_ij(x))。
- C05: 每个 x 的 V_lat(x) 中纯一阶/纯二阶/高阶占比；min interaction share / order penalty。
- C06: 对全部 x 的非线性 self share（PCE）：先每条件 norm 再平均 vs 先平均再 norm。
- C07: 条件矩阵全局/逐参数/逐试次 sparsity；聚合 a=0,.5,1；每种 × 6.1 中 S0/S2/S3/S4。
- C08: 跨 X cluster 的条件指标，K=4,8,16，equal/size/energy weights；同一个 loss 用于每组；同时比较 mean, max, smooth-max (logsumexp with fixed temperature .05,.2)；不针对某组设特定规则。
- C09: 作用模式的集中度：将每行 profile 除以行总量，比较两行 profile 的 cosine overlap / Hellinger overlap，等权或 sqrt(mass_i mass_j)；该指标可能惩罚必要重叠，保留为候选。
- C10: 基于 signed PCE coefficient functions c_alpha(x) 的共同角色：linear coeff vector across x 的协方差对角化、mean/modulation 两个矩阵联合对角化、conditional anchors 多矩阵联合对角化；loss=sum squared offdiag / sum squared Frobenius（逐组或整体）；固定同一测度，不能把系数绝对值或平方后直接旋转。
- C11: 条件能量矩阵的 low rank / effective rank / stable rank。首先检验是否对 R 真正敏感；若是旋转不变量则只作 control，不拿其优化。
- C12: 仅 X 整体 block 的 mean vs modulation：分别对 MALL/XALL 或 MMAIN/XMAIN 计算，lambda=.25,.5,.75，外加 adaptive weight = V_mod/(V_mean+V_mod)（全局、固定、无 T）。

### 6.4 P-series: PCE/Hermite/Legendre 结构（重点）

普通 Sobol 会把 ab 在45°旋转后的 u1²-u2² 当成无交互主效应，所以需要区分多线性和自身非线性。

- P01 Coefficient sparsity：PCEALL 全局 S0/S1/S2/S3/S4/S5/S6/S7；剔除 alpha_U=0 的纯刺激项。
- P02 Grouped coefficients：按 latent axis involvement、exact support、total degree、X basis、trial、anchor 分组；每组 S0/S2/S3/S4，a=0,.5,1。
- P03 Self nonlinearity：SELF 的 share=sum_i energy_i/V_lat（重复计数版本明确）；各轴的 normalized self support S0(c=.003,.01,.03,.1)、S2(.1,.25,.5)、S3。另计算 NONMLIN 唯一项计数，避免重复计数影响。
- P04 Pure nonlinear main：NLM 同 P03；与含 interactions 的 SELF 分开；对非线性主效应相对于本轴 total 作用的比值 NLM/(TOTAL+δ V_lat) 和 SELF/(TOTAL+δ V_lat)，δ=.001,.01,.1；mean 与 soft support。
- P05 Multilinearity preservation：NONMLIN share、nonmultilinear coefficient sparsity、支持大小；不惩罚 MLIN 的存在；额外比较 MLIN 内部稀疏（允许必要交互但不要无意义混合）。
- P06 Mixed sparsity：MIX、POWPAIR 全局与逐行；unique pair/ordered exponent 区别；pure multilinear mixed / nonlinear mixed 各自归一或以 V_lat 归一。
- P07 Degree-weighted complexity：每项 energy×(|alpha|-1)^p 或 energy×sum_i max(alpha_i-1,0)^p，p=1,2；按总 latent degree 单独稀疏。Gaussian isotropic 的总阶能量是不变量，纯总阶惩罚作为 control；只在支持/各轴幂次分布改变时才可能识别旋转。
- P08 Derivative-free profile：PROFILE 行/列 global/row/col loss，a=0,.5,1；不同作用类型的 row sparsity，跨轴功能分离；对每个 profile column 做 unit-energy 与 V_lat 两种归一。
- P09 Latent×X coefficients：COUPLING global/row/col sparsity；alpha_U exact singleton / all support；X 的常数/非恒定 basis 分开；条件 Hermite/Legendre 的 mean coefficients 与 coefficient variance 分开。
- P10 Relative polynomial nonlinearity：SELF/(LIN+SELF+δ V_lat)，δ=.001,.01,.1；用 total-linear involvement 版本作对照；SELF 取主效应或 all terms 两种。
- P11 Conditional PCE：按 x/anchor 先计算 P01–P10 的核心 S0(.03)/S2(.25)/self share，再 E_X 等权/能量权重；比较先平方聚合再计算 loss。
- P12 Tensor symmetries：按指数 partition（degree2: 2 vs 1+1；degree3: 3 vs 2+1 vs 1+1+1；degree4+: 同理），对 partition-specific coefficient supports 做 share/Soft-L0；不要重复计数 permutation multiplicity，使用 normalized coefficient。
- P13 Effective expression length：每项复杂度 cost=number of active latent axes + eta*number of nonlinear powers + gamma*number of active X groups，eta=.5,1,2，gamma=0,.5,1；对 soft support count 加权；不是严格 symbolic expression length，仅正交展开代理。
- P14 Functional contrast：DIFFSELF/DIFFMIX 的 share/Soft-L0/Hoyer/relative block energy 及与 CMAIN 的固定融合，作为无导数但非纯 Sobol 对照。

对于 P03–P06，必须输出理想 ab 的具体角度曲线，确认纯交互惩罚最小于45°、self 非线性惩罚最小于0/90°，以及联合指标可能如何折中。A3 只作为验收/诊断例，不据此选定跨模型专用权重。

### 6.5 F-series: fixed fusions / adaptive fusions

先固定 core components（每个 exact ID 从 registry resolve，不允许运行时模糊匹配）：

    global FULL S0(.03)
    global UXT S0(.03)
    global UUT S0(.03)
    CMAIN row a=.5 S0(.03)
    CTOTAL col a=0 S0(.03)
    C01 mean conditional main S0(.03)
    C04 total interaction S0(.03)
    MALL/XALL block fusion equal
    P01 coefficient global S0(.03)
    P03 SELF all-term share
    P03 SELF all-term soft support c=.01
    P05 NONMLIN share
    P09 COUPLING row a=.5 S0(.03)
    P10 relative self mean delta=.01

按这14个 core 全部两两组合，lambda=.25,.5,.75（若全部 feature 有定义则273个 pair 配方）；禁止将 NA 当作0改善排名。部分 core 仅特定 measure/estimator 有定义，不适用的配置保留 NA 并列出原因。优先比较同一 estimator 可共用的 core。增加至少以下固定3/4项组合：
- FULL + SELF + NONMLIN；
- CMAIN + CTOTAL + SELF；
- MALL + XALL + SELF；
- COUPLING + SELF + UUT；
- CMAIN + COUPLING + P01 + SELF；
- mean role + modulation role + self share + mixed sparsity。
每组 equal weight，并增加 (.5,.25,.25) 对前三项的轮换权重（仅3项组）；各原子都归一到明确可比尺度。

Fz：对上述 core 的 loss 用同一64/200个 Haar null（预先 seed、同一 estimator/fidelity）计算 median/std 或 median/MAD，固定校准后求和；标准差低于 1e-8×尺度或完全平坦时标为无信息，统一忽略该 component 并重新归一；全部无信息则 flat。不得每次 R 重算校准。固定 D 高保真须使用 D 独立校准或明确沿用 C 校准。

Adaptive（盲、不随 R 变化的权重优先）：
- Gaussian PCE 非线性总阶占比 w=energy degree>=2 / V_lat（旋转不变），L=(L_role+s*w*L_self)/(1+s*w), s=.1,1,10。
- 由固定基准 Haar 面板估计 NONMLIN 的平均比例（不是候选 R 自己的比例），同上；与上一个不同，可能敏感于参考分布，记录。
- 依据 independent replicate 的估计方差/held-out surrogate error 给各 component reliability weights，w=1/(noise_variance+floor) capped ratio 10:1；只用盲信息。
- 多估计器 rank agreement / median loss：各 estimator 先固定 Haar z-score，再等权/可靠性加权。不能按 T 选择 estimator。
- 最坏组/minimax：跨固定 X clusters 或固定 reference scales，minimise max / smooth-max 标准化损失（温度 .05,.2）；不针对模型身份改组/尺度。
- 多目标 Pareto 作为诊断，最终必须提供**单一预定选择规则**，例如标准化 loss 的等权 minimax 或距固定理想点最小；不得从 Pareto 集合按 T 选 R。

所有指标族必须记录重复/等价关系、不可识别性、signed permutation invariance。允许迭代添加更多通用结构原则，但每轮明确推导、注册、测试和冻结；不能仅按失败模型的已知公式添加专用权重或给某模型特判。

## 7. 计算架构、优化与分阶段预算

建议文件树（新建，全部新写入仅在 Lab13 与对应输出目录）：

    metric_lab/13_sobol_rotation/
      README.md
      configs/
        panel.json
        measures.json
        metric_registry.json
        budgets.json
        experiment_manifest.json
      sobolrot/
        common.py             # paths, hashes, fixed panel
        io_adapter.py         # read-only frozen sources, split and scaler checks
        measures.py           # measure protocols, support audit (blind-safe)
        sampling.py           # QMC/MC, anchors, X panel, CRN
        surfaces.py           # frozen decoder / D0,D1 surrogates (blind)
        estimators/
          pick_freeze.py
          conditional.py
          hermite.py
          legendre.py
          x_basis.py
          finite_contrast.py
          dependent.py        # separate exploratory estimand
        features.py
        metrics/
          scalars.py
          registry.py
          sobol.py
          conditional.py
          pce.py
          fusion.py
        cache.py
        optimize.py
        blind.py
        lock.py
        eval_only/
          oracle.py
          support.py
          bridge.py
          screen.py
          recovery.py
        report.py
      tests/
        test_source_contract.py
        test_measure_support.py
        test_estimators.py
        test_pce_rotation.py
        test_metric_invariance.py
        test_truth_firewall.py
        test_end_to_end.py
      run.py                  # stage CLI
      run_all.py              # phase orchestration, workers, resume
      collect.py              # csv/npz/plots/zip
      EXPERIMENT_LOG.md       # every iteration, not overwrite failures

    outputs/metric_lab/13_sobol_rotation/<run-id>/
      manifest/ registry/ cache/ oracle/ inferred/ screen/
      candidates/ blind/ locks/ eval/ results/ figures/ logs/

实现统一 CLI，至少支持 --run-id --phase/--stage --model --measure --estimator --frame --channel --degree --n-qmc --n-x --n-anchors --seeds --search-seeds --budget --metric --shortlist-from --device --chunk --jobs。运行目录包含完整 resolved config、git SHA 和依赖 hashes；改变任一配置必须另用 run-id 或严格参数化 cache key，禁止静默复用不匹配缓存。原子写入 tmp+rename、失败可 resume、日志包含 stderr/exit code、每个 model stage 独立。CPU BLAS threads 限制1，Windows cmd/PowerShell 与 HPC 均可；GPU 批次串行避免显存争用。不得把 NP checkpoint/大数据/私密文件推 GitHub。

### 7.1 资源预算（默认初始建议，可按实测速率统一调整，不按模型成功与否调整）

| Fidelity | QMC n（每个 A/B replicate） | 随机 X | 固定 bank | 局部锚点 | PCE degree | 搜索 |
|---|---:|---:|---|---:|---|---|
| smoke | 64 | 8 | 预先随机32 | 4 | 2 | identity+4 angles+8 Haar |
| P0 pilot | 256 | 32 | 预先随机128；最后完整 | 16 | 2/3 | shared sweep +64 Haar |
| P1 | 1024 | 64 | 全500 | 32 | 3/4 | 128 Haar (k<=4),512 (k6), top3/5 refine |
| C | 4096 | 128 | 全500 | 64 | 4/5 | S0 historical starts/refine |
| D | 8192或16384 | 256 | 全500 | 128 | 5（6仅必要） | 独立高保真 ranking/refine |

PCE regression 样本数需至少 4×basis size（优先8×，更大验证），不能用256点拟合462项然后以低训练误差通过；不足则单独升预算。直接 E01 只对 shortlist/关键配方及 synthetic 使用高预算，先用少量 R 确认 estimator。一阶/total/pair/full 子集需求分级，避免对每个 R × anchor × 500 bank × 63 subsets 全量暴力。先 benchmark 一次 forward/feature 生成速率和内存，再生成全 run 计划。按统一估计预算控制批次（默认先在本地 CPU/GPU 小试，再按实际资源分配，不擅自创建收费计算/无限任务）。若预算不足先完成 Oracle 和 PCE pilot，保留缺失表并给续跑命令。

### 7.2 旋转搜索

所有 candidate loss 为 min，R∈O(k)；对符号/排列不变目标只需一个等价连通分量，但记录等价性。k=2 用 dense 0..90° grid (pilot 901，C 3601) + bounded refine；若目标不具有 signed-permutation invariance 则修正实现或标为不符合主研究，不缩短搜索空间。
k=3/4/6 复用 Lab08 Givens optimizer（只读），Haar starts、去重 modulo signed permutations、逐步缩角局部精修。S0：k2/3/4=400 starts/8 refine，k6=2000/30；S1=2000/40、k6=10000/150。先共享同一 Haar/sweep 库的 feature 向量，筛选候选时一次求值所有 metric；PCE 快引擎才大量 refine。E01 direct 短名单可采用 coarse→fine、多保真 successive halving，保留不同局部极小值。禁止将 R* 当 search start 或 tie-break。平坦指标判 flat，近似等价低 loss minima 若方向差异大则标 ambiguous，不能只报其中恰好恢复好的解。

每个积分种子与搜索种子分离；开发 P=31，复验 C seeds31,73,101；D=211,307（independent，固定在方案里）。最终每个 candidate 从9个盲搜结果按独立 D loss 排名，选择 minimum，数值并列则固定字典序或预定稳定性规则。可用 D refine 另报，不得混作单一 deployment。保存 all finalists、trace、loss C/D、orthogonality、近最优旋转距离、forward count、seconds。R* 的 loss 只在锁后计算，用于解释 objective/estimator vs optimizer 问题。直接 estimator 误差不小于 loss 差时使用 replicate standard error/CI，不武断把随机噪声分类为目标失败。

## 8. 实验执行顺序（必须真正运行、自动汇总）

### W6-00 验收、冻结与微型解析实验

先实现 tests 与 prepare。Synthetic 不用30个模型的真值调指标，验证正确性：

1. 常数函数无信息；单轴线性 f=u1；加性多轴线性；f=u1*x1+u2*x2；f=u1*u2；f=u1*u2*x；f=u1²-u2²；f=u1*x+u2²；f=u1 exp(u2*x) bounded local；纯截距与 stimulus modulation；固定 X bank 构造强相关列。
2. 给已知独立 Gaussian/Uniform 的 analytic variance、纯/total/superset Sobol，验证 direct estimator 在误差区间内，PCE exact polynomial 接近机器精度；A3 乘积的 sin²(2θ)/cos²(2θ) 方差转换；mean+mod=cond；sum pure ANOVA=V_lat；PCE 线性/非线性支持正确。
3. 随机 R 直接 f(R^T u) 与缓存转系数预测一致；Hermite 各阶能量守恒、Legendre 不错误假定守恒；符号/排列下 loss invariant；R 逆变换；k=1或p=1、zero block、全列常数、NA、近零方差、raw negative Sobol、projection、重复样本。
4. 支持域检查：所有合法 anchor/R/扰动均在真实域内；非法组合明确报错，不能 clip；固定 bank 全行不能被重组；原模型函数与 Oracle port 一致。Oracle 与盲进程的路径隔离测试。
5. 运行 mini end-to-end：两个 synthetic；再选择 A3/A7/C1/CR3 的冻结 payload 作 smoke（仅验收运行，不根据 smoke T 调指标；随后所有30模型必跑）。比较旧 W5 源哈希，不改数据。
6. 输出 W6-00 acceptance.csv，每条 pass/fail、异常、误差、环境版本；有数学/源输入错误先修复再跑。验收 fail 不计为科学失败。

### W6-01 Oracle screen — 解析原则

对30个模型使用 M02-LU + E01/E03（支持安全），先完成全部 atomic/fusion 的 shared Givens sweep：每个>=2维 subset，角度0,15,30,45,60,75,90，按历史固定 Givens 顺序。加128 Haar probes（P0可64，正式128）。每个 metric 输出 per-group curve、strict perfect（所有近最优角仅0/90）、strict marginal（所有近最优角在0/15/75/90）、flat/undefined、margin、random-better fraction。数值 tolerance 根据固定 absolute/relative 与估计 replicate noise 定义，不按模型结果改变。估计不确定时标 inconclusive，增 n 确认，不当 pass。

按模型、种子、measure、estimator、channel 记录 coverage 和所有失败。O-surrogate-extension 与 true-direct O 分表。主 Oracle 先用 E03 快筛，并用 E01 direct 复验 top 和代表性困难 case；若代理与真值 direct 不一致，不给代理冠以 Oracle 成功。可对 M03 及适用 M01-G 的模型做单独敏感性，不将部分模型的好结果拼出30/30。全局数值搜索至少覆盖 oracle lane 的 top12 与每族代表；实际 pass、L_identity、d_sp、ideal/transfer UT。若发现某指标对所有模型 Oracle 局部或全局成功，优先在独立 seeds 确认，但不阻断其他路线。

### W6-02 Inference screen — 无导数结构推断

冻结 Decoder，先 M01-G/E02、M02-LU/E03；两 frame、B eta/C continuous。拟合代理并验证 held-out 预测，输出 D1 approximation quality 与 E01 direct Sobol feature agreement，必要时增 degree、正则、样本。比较相同 anchor/X/尺度下 Oracle 与 Inferred（Q R*，仅 eval）。报告 loss Pearson/Spearman、normalized RMSE、endpoint preference、estimated Sobol block discrepancy、top negative mass、support/coverage、rank concordance。Oracle 不适用的 M01-G bounded toy 标明 incomparable，而不是把它记作 Oracle fail 或声称有 exact O 曲线。

逐步测试：
- M01-G Hermite 度数2–5与参考尺度；
- M02-LU 半径、锚点、条件 X；E01 vs E03；
- 条件 X 与 X basis；随机 X 独立列 ANOVA；固定 bank categorical；
- B probability channel；D0/D1 分别；
- M03/M04/M05 如基础路线不足。M05 先验证依赖输入的数学定义：固定经验联合律，conditional expectation 通过 TRAIN fit/VAL error 估计；非独立情况下 hierarchical orthogonality 与方差交叉项必须明确，不能直接把 Mobius 差称非负 Sobol。若无法可靠实现，标 exploratory deferred 并报告原因。
- E05 finite-contrast 和 proxy 比较在前两路线失败时启动，不要退回 Hessian 作为本波主算法。

### W6-03 跨模型 shortlist（非必要 Oracle 条件）

建立三个 lane：Oracle-only、joint O/I（可比测度才算）、inferred-only。每 lane top12（固定 metric×frame×measure×estimator×channel×degree 或预定义盲 proxy selection），每个新指标族至少保留1个代表，外加 historical comparisons。排序首先全30 strict pass/mean frac，其次 min per-family frac、随机反例率、估计可靠性、计算成本；并列固定 ID 字典序。候选中保留若干对 A8L/A10/A10L/A11L 有高诊断价值的通用 metric，但不能为这四个模型单独定义 deployment，也不能为了它们删除经典模型。记录选择规则、全覆盖分母与 selection manifest；任何使用 T/R* 筛选均标 development。不能把不同模型的各自最佳 measure/estimator 混合作固定配置。若某候选不能跨所有30定义，留 diagnostic，不进入 universal lane（可通过统一新定义解决 NA，另登记版本）。

### W6-04 实际 blind 与 Oracle global

对 shortlist 所有候选、全30模型、两个 frame 或锁定 frame，执行 7.2 数值搜索。先 P1 pilot，所有模型必须完成。不要只画0~90曲线就宣布盲旋转成功。锁定输出和 cache manifest 后才读取 T/R* 评价。对于 Oracle 运行在合法域的真实函数可求实用恢复；代理延拓与真实 Oracle 分开。在 pilot 中完成至少 top configs 的 E01 direct 独立复评，避免仅 PCE 拟合误差造就虚假的低 loss。对于 estimator reliability 不足，增加预算作为同一 metric 的估计精度检验，不能改变目标定义。

### W6-05 失败机制与迭代研发（关键，不能第一轮失败就停止）

每个未通过配置归类：
- O fail + I fail：原理/测度不适合或估计误差；检查 direct、局部支持、普通 interaction 与 self 的冲突。
- O pass + I fail：Gap 2；使用同一方向和同一参考 panel 比较真实 f 与 d；做 eval-only affine bridge（T≈B Z+c，TRAIN fit），分开 orthogonal alignment、affine mismatch、decoder response mismatch、代理逼近误差、domain shift；bridge 不能作为部署输入。
- O fail + I pass：保留候选，不能因为 Oracle fail 抹掉实际成功；报告 estimand/representation 差异。
- I sweep pass + blind fail：检查全局反例、近似多极小值、搜索预算、D 独立 ranking。
- 低于 L(R*) 的错误旋转：在独立 D 仍低于参考且超过噪声才归为 objective/estimand issue；若 D 反转则 estimator/selection instability；高于参考且搜索未收敛则 optimizer budget。监督 R* 只是 recovery reference，不一定是唯一真实方向。
- PCE surrogate fail 而 direct pass：提高 degree、改善拟合/参考测度，或使用 direct refinement；不要将 surrogate loss 当作真实 Sobol。
- direct 与 surrogate 都 fail：换新的通用结构 metric family，而不是只扫描同一阈值。

失败后按以下优先队列开展第二、第三批（每批独立 run-id、预先记录 hypothesis、改动、registry diff；全30重新评价选中候选）：

    Batch A: M01-G Hermite conditional + M02-LU Legendre/local + direct验证
    Batch B: SELF / NONMLIN / profile 与 conditional roles、superset、全阶 coefficient fusions；
             对单 X、必要乘法、截距做消融，不按模型选规则
    Batch C: reference scale/anchor、M03/M04、X grouping、E05 D1/D0 proxy、
             probability vs eta、finite contrast、估计噪声控制
    Batch D: 盲自适应 fusion、minimax across fixed measures、M05 dependent-input、
             新的通用正交函数展开/函数分解原理（先写数学和单元测试）
    Batch E: 对最强固定配置做 independent C/D 高保真与 optimizer refinement

若一种分布/估计器在 Oracle 无定义，不要强行填补；用另一路合法的共同测度继续。若想引入额外方法，必须与“黑箱函数、正交旋转、通用简单性、冻结输入”相容；可以做文献调研（Sobol/total interaction/PCE/dependent ANOVA/functional decomposition/active subspace），把来源和公式写进新 batch note，不能只堆指标名称。ICA/PCA/Hessian 可作为历史或额外对照，但不能用真值选择轴，也不能以回到旧 Hessian 结果冒充 Sobol 成功。

**执行者的停止规则：**
1. 达到 T0 后仍要完成 E（多种子复验），不能凭一个 pilot 停止。
2. 达到 T1 且数学验收、盲锁、独立 D 检验全部通过，则冻结 algorithm_lock_W6.json，整理可执行的单一部署程序及完整报告；不再无目的穷举。
3. 未达 T1 时，按 A→B→C→D 的证据驱动顺序继续。默认每次只针对有数学/诊断理由的因素开展小批次；至少完成两次有实质新结构的迭代，而不是重复调同一个 Soft-L0 c；若用户预算允许继续，优先尝试尚未检验的完整 family。
4. 不允许无限无反馈地运行；遇到数据缺失、不可修复环境、算力/时间预算耗尽、或所有合法路线均有明确数学反例时，保留完整可恢复状态、已完成分母、best fixed coverage、失败原因、下一批准确命令与剩余成本，再向项目负责人汇报。不得声称已经成功或悄悄放宽标准。“直到得到想要结果”是科研目标，不是允许数据造假、无限搜索或保证30/30的理由。

### W6-06 确认与部署

冻结 metric、measure、estimator、frame、channel、X sampling、scale/anchor law、proxy selection、seed、fidelity、优化器、D ranking、NA rule 和代码 hash。运行全部30模型 C×3 integration seeds×3 search seeds，独立 D=211/307。若因失败需要改任何设置，另立 W6 revision 并从确认阶段重新计数，不把前一轮的成功 seed 与后一轮拼接。报告单固定、所有 seed 通过、独立 D 部署、最差模型、MCC min/leak max。输出失败时亦生成 final report。独立泛化检验未来另立新 panel，不能把本面板上的反复开发当成 held-out 泛化。

## 9. 评价、图和输出（完整交接必须包括）

每条运行状态包括 not_started/running/ok/invalid/flat/inconclusive/error/budget_exhausted；未运行不从分母删除。所有 csv 的主键必须唯一，检查 30×候选×seeds×frames 的预期行数。生成：

    results/
      acceptance.csv
      source_manifest.csv
      metric_registry.csv
      expected_jobs.csv
      estimator_diagnostics.csv        # source/measure/support, negative mass, closure, surrogate VAL
      estimator_agreement.csv          # direct vs PCE vs proxy
      oracle_screen.csv
      inferred_screen.csv
      curve_alignment.csv
      oracle_global_recovery.csv
      blind_recovery.csv
      deployment_recovery.csv
      fixed_coverage.csv
      per_model_best_diagnostic.csv
      failure_categories.csv
      family_ablation.csv
      seed_robustness.csv
      runtime_budget.csv
      oracle_rotations.npz
      oracle_ideal_correlations.npz
      oracle_transfer_correlations.npz
      found_rotations.npz
      recovery_correlations.npz
      supervised_correlations.npz
      blind_lock.json
      algorithm_lock_W6.json           # 仅当确认成功，否则写 candidate_lock + status
      summary.md
    figures/
      all30_coverage.png
      O_I_curves_by_model/
      loss_vs_MCC/
      UT_same_metric_oracle_vs_blind/
      UT_top3_distinct_metrics/
      Sobol_blocks/
      estimator_convergence/
      four_hard_cases/
      seed_stability/

图必须明确 T 行 / matched U 列、真实参数名、signed 与 absolute 版本、MCC 与 leakage，保存数值矩阵而不只 PNG。特别对四个 W5 困难模型和 A1/A3/A7/CR3/CR3L，**同一 metric** 的 identity、supervised、Oracle ideal、Oracle transfer、actual blind 五组 UT 热力图及同一 measure 的 loss 曲线并排；若 Oracle 不适用则标 NA，不能用单位矩阵假装实际 Oracle。另作每模型 top3 distinct metrics（按跨 seed median MCC，选择最接近 median 的实际结果，列出 pass rate/leak；仅 post-hoc diagnostic），与固定最佳算法的全部30图分开。

每个配置报告真值无关的 loss 和预测质量、sample variance、Sobol estimates raw/projected、PCE coefficients/degree 贡献、角色矩阵、支持覆盖率、搜索次数、CPU/GPU 时间、成功判据；保存可重放的 R 和 exact measurement config。生成 compact key.zip（所有表、图、锁、registry、manifest、曲线关键数组、完整 Oracle/Inference/盲相关矩阵；巨大模型/原始数据/全缓存不打包，另列路径与哈希）。如需要可选 --include-curves/--include-traces。README 写明结果中未包含的原始数组，因此哪些哈希仅可在本地复验。

## 10. 命令约定与执行交接

以下是 agent **需要实现并实际通过验收** 的 CLI，不是当前已有可运行脚本；不要在实现前声称命令成功。使用仓库根目录现有 py11，不安装不必要的依赖。优先 numpy/scipy/torch/pandas/sklearn/matplotlib；SALib/chaospy 如使用须记录版本并测试与自实现等价。

    git pull
    conda activate py11
    python -m unittest discover -s metric_lab/13_sobol_rotation/tests -v
    python metric_lab/13_sobol_rotation/run.py prepare --run-id W6A
    python metric_lab/13_sobol_rotation/run_all.py --phase smoke --run-id W6smoke --jobs 2
    python metric_lab/13_sobol_rotation/run_all.py --phase oracle --run-id W6A --jobs 3
    python metric_lab/13_sobol_rotation/run_all.py --phase screen --run-id W6A --jobs 3
    python metric_lab/13_sobol_rotation/run_all.py --phase search --run-id W6A --jobs 3
    python metric_lab/13_sobol_rotation/collect.py --run-id W6A
    python metric_lab/13_sobol_rotation/run_all.py --phase validate --run-id W6C --shortlist-from W6A --seeds 31 73 101 --search-seeds 31 73 101 --budget S0 --jobs 3

还需 --phase all 一次串接 prepare→oracle→inferred→screen→shortlist→oracle-search→blind→lock→evaluate→report；--phase oracle 可独立执行不需要 Decoder 预测（prepare 可核查冻结来源）；--phase search 只使用已有合法缓存、shortlist，--phase validate 使用冻结 shortlist/algorithm lock，不重新按 T 选择候选。单模型重跑只能用于恢复指定缺失 job 或诊断，最后必须恢复全 panel；不同设定不能写进旧 run-id。并行按 model×cache 或 metric-group 分配；stdout 有实时 stage/完成/失败计数。每步检查返回码，失败不得继续产生假完整的 report。记录总候选数、有效数、运行时间及每次重新运行的理由。

AI agent 的第一项工作是读源、查本地 data/checkpoint、实现 W6-00，再按照验收逐步实现/运行 W6-01～06。每轮结束将代码与详细结果 README（不覆盖本协议原始版本；另写 results/README 或 EXPERIMENT_LOG 条目）提交到 GitHub；结果数据 ZIP 保存在本地。若尚无 GitHub 写权限或运行环境，明确报告 blocker 与可复现文件，不假装已经执行。最终回答需包含 best fixed configuration 的完整定义与固定覆盖、all-seed结果、四个困难模型是否解决、与 W5 的直接比较、科学结论及局限。核心目标始终是**在固定生成模型和固定学习表示下，发现能够跨模型恢复参数轴的通用、无导数、真值无关的函数简单性指标**。
