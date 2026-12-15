# Lab 15 / DSC — 数学定义、实验波次、实现及执行计划
配套 [README](README.md) 是上位协议。本文件定义待实现方法和默认网格，不是已运行结果。任何调整须预注册并记录理由，不得按真实参数或模型名改规则。本lab优先执行不需要Decoder的DSC-A。若其他lab已实现相同estimand，记录源码、配置、实际结果和差异；不重复相同实验，不借用其真值选择结果。

## 0. 文献与假设
以下是方法来源，不声称这些论文解决了认知参数旋转。执行者需查全文、核对公式适用条件和实现，记录版本：
- Li (1992), On Principal Hessian Directions for Data Visualization and Dimension Reduction, JASA, https://doi.org/10.1080/01621459.1992.10476258 ：Gaussian Stein平均曲率。
- Yang, Balasubramanian, Wang & Liu (2017), Estimating High-dimensional Non-Gaussian Multiple Index Models via Stein’s Lemma, https://proceedings.neurips.cc/paper/2017/hash/4db0f8b0fc895da263fd77fc8aecabe4-Abstract.html ：高阶score的非高斯推广。另 https://arxiv.org/abs/1709.08795 。
- Torop et al. (2023), SmoothHess, https://proceedings.neurips.cc/paper_files/paper/2023/hash/9ef5e965720193681fc8d16372ac4717-Abstract-Conference.html ：高斯平滑NN的Hessian与Stein估计，不等同于真生成函数恢复。
- Davydov & Schaback (2018), Minimal Numerical Differentiation Formulas, https://arxiv.org/abs/1611.05001 ：不规则点云的多项式精确微分权重。
- Fan & Gijbels (1995), Data-Driven Bandwidth Selection in Local Polynomial Fitting: Variable Bandwidth and Spatial Adaptation, JRSS B 57(2), 371–394 ：局部带宽/偏差方差。
- Lim, Estimating a Function and Its Derivatives Under a Smoothness Condition, https://arxiv.org/abs/2405.10126 （2024 preprint；Mathematics of Operations Research 50(2), 2025）：未知函数在光滑性假设下估计导数，不能直接套其有限样本或渐近保证到本lab。
- Peebles et al. (2020), The Hessian Penalty, https://arxiv.org/abs/2008.10599 ：潜轴交互稀疏及已训练生成器方向发现。
- Afsari (2008), Sensitivity Analysis for the Problem of Matrix Joint Diagonalization, https://doi.org/10.1137/060655997 ：联合对角化唯一性及扰动。
- Bunker et al. (2025), Autoencoders in Function Space, https://www.jmlr.org/papers/v26/25-0035.html ：函数空间、积分与Sobolev思想，不是未知导数估计的解决方案。
本计划的加权弱形式、矩阵能量拼接、Riesz估计、响应流形法向曲率组合是针对本项目的待检验扩展，不声称为上述原论文已证明的完整算法。

## 1. DSC-00：历史审计、基线与验收
首先建立 audit_overlap.csv：逐方法列 old lab/run/config/source line、estimand/frame/channel、anchors、h/邻域、support选择、拟合目标、是否有全30/新种子、实际结果、与本计划差异、是否复用。审计Lab08–14可用代码/报告，特别检查W6C固定步长、W6D observed-Y correction、Lab14 DM-A/C/D/E是否已实现局部回归或二阶Hermite矩；不能只靠grep无命中宣布新方法。历史checkpoint和数据只读。
控制组 REF00 identity/PCA/orthogonal ICA（固定规则）；REF01原AD G/UX/UU；REF02小步中心FD验证数值求导；REF03 W6C .5/1/1.5 SD及已有最佳固定公式（从源码原样读，不以记忆猜metric ID）；REF04旧Lab12 G/UX/UU/SL0；REF05普通固定KNN二次/固定Gaussian smoothing；REF06普通观测Y多项式回归/残差校正（只匹配历史配置，非全面重跑）。只在复现必要时重跑。原始历史结果不可充当新轨道盲选择。
必须执行单元及synthetic sanity：
- linear, quadratic, cubic, a*b, additive, oscillatory perturbation, anisotropic Gaussian/non-Gaussian V, correlated X, binary sigmoid和noisy continuous。验证F/P/D同estimand时的公式、链式转换、数值误差、方向变换。
- 同一有限观测点上加消失但二阶不为零的函数；同时构造曲率增大和减小例子。固定h误差界、步长偏差与误差放大测试。
- a*b在45°变成平方差；offdiag-only可偏好错误轴。各向同性H和线性H=0须报flat/undefined；不可称识别成功。
- 非高斯V下Gaussian pHd偏差；真score/真密度仅synthetic验收；有依赖X及不均匀试次数时验证subject等权、联合score/设计修正，拒绝错误独立假设。
- compact weak test的边界项（构造未消失反例）；正交基Parseval在有限多项式exact case，非正交Gram correction、有限基能量下界；正负H抵消、平方噪声偏差及cross-fit负值。
- meshless多项式精确性、rank deficient cloud、重复Z和缺失X方向、数值单位转换；正交旋转后同一邻域估计/张量收缩一致（float64 rtol1e-8或记录合理绝对误差）；对小方向覆盖拒绝。
- SmoothHess在已知quadratic下正确，Gaussian截断后不能继续套未截断恒等式。
- 响应流形normal投影在已知光滑可逆warp下消除二阶坐标项、非满秩或mask变化时失败标记；普通H误差不必随normal误差单调。
- 二元概率与logit链式；禁止直接Y logit；固定bank真实行对齐、随机X禁止误reshape。
- 文件防火墙主动读取T/旧R/checkpoint（D）必须拒绝；锁后篡改检测；正交优化器、tie/flat、seed、并行锁、断点恢复、归档校验和旧source无写入。
- smoke C1/CR3/A3/A7及至少两种L；仅用于I/O和计算稳定性，不按恢复结果调整某模型；最后30个payload全部验收。acceptance.csv逐项pass/error/time。数学/工程不通过不进正式；科学假设失败保留。

## 2. DSC-A（最高优先级，独立Decoder-free）：从实际观测直接估计平均二阶结构
### A.0 估计对象与层级
设V为冻结frame，m(v,x)=E[Y|V=v,X=x]，q为按被试等权、被试内trial等权的观测联合分布。记每个被试贡献 c_s = count_s^-1 sum_t c_st，估计量 N^-1 sum_s c_s；同一被试所有trial共享V，不能按M个独立样本算SE。固定bank可视X为离散条件/题目索引；连续random-X用联合或条件密度，若存在自适应/未知设计，不能假定独立。
选择目标参考测度 μ(v,x)=r(v,x)dv dx 或 dv×离散bank。若m可微、r φ满足边界项消失及可积性，且q在目标支持为正：
M_ab,j = E_μ[φ_j(V,X) ∂_va∂_vb m(V,X)]
       = ∫ m(v,x) ∂_va∂_vb [r(v,x) φ_j(v,x)] dv dx
       = E_q[Y * ∂_va∂_vb(r φ_j)/q].
这就是主对象，不需要逐点估计H。固定bank的积分对X替换为参考权重求和，按实际q(X|V)修正；若每被试完整相同bank且均权，则已知设计简化。一般条件X通过φ含ψ(X)；可对离散组分别估矩、连续X使用实际行的基函数，不要求相同x的重复观测。所有reference r、basis、q nuisance、mask固定在TRAIN/独立fold，R前锁定。q是密度/质量函数，离散/连续混合用对应测度。
A的纯矩阵主算法禁止加载checkpoint、f_D、代理、预测p/logit或任何网络派生矩阵；允许只从V/X估计密度、score、设计、Riesz权重，允许用Y构造矩。含响应回归的增强另标 A-aug，不可冒称纯矩阵。连续Y估均值H；binary Y只对应p的H，不直接对应eta的H。需比较原Lab14普通raw moment而不是把 E[Y VV^T] 不加修正叫Hessian。

### A1 Gaussian Principal Hessian Directions 与条件化
对于 V~N(μ,C)，s=∇log q=-C^-1(V-μ)，S2=ss^T-C^-1。若X独立于V或使用正确条件Gaussian score、可积：
M_0=E[Y S2(V)] = E[H_VV m]（相应积分）。
同样估 M_j=E[Y ψ_j(X) S2(V)]；ψ_j为常数、中心化/正交线性、多项式、splines/RBF及真实bank dummy。固定bank逐列均值和等权Gram。比较原始Y与在已知有效条件下的中心化Y、X-only residual；如果 score权重积分非零，减去nuisance会改变目标，必须加回其解析矩或明确新estimand。非Gaussian V中的Gaussian公式只是错设基准（pHd-like），不能称准确。s9_2不是whitening；内部完整C白化须把H恢复到V坐标。检查C条件数、Gaussian QQ/marginal skew/kurtosis、相关性、heldout Stein residual；Gaussian prior不代表posterior means Gaussian。
A1b 加权Gaussian Stein（r=q，φ含V和X）：
W_j=φ_j S2 + (∇_vφ_j)s^T+s(∇_vφ_j)^T+H_φj。
M_j=E[Y W_j]。φ：常数、低阶Hermite/多项式、各向同性RBF、compact bump与ψ(X)乘积；不同方向的矩可抵消全局mean cancellation。通过synthetic f检验每项系数。

### A2 非高斯score：不使用响应面
r=q 时同式 S2=H_q/q=H_logq+s s^T。若X相关，正确使用 s_v=∂_v log q(v,x)=∂_v log q(v|x)；仅有已验证独立设计或正确importance调整才用边际q_V。候选：
- 全协方差Gaussian错设基准；
- GMM 组件1/2/4/8、协方差full/共享/diag及ridge（解析score/H_logq）；KDE isotropic/全矩阵、h倍数 .5/1/2（密度和导数解析计算、避免下溢）；
- score matching（可微RBF/RFF/小型光滑score网络），一阶score Jacobian sym+ss^T；另用直接二阶score匹配，记录不同估计目标；不强制新深度依赖。若分量估计不保守/不可积，不把它说成真实密度。
所有密度/score按被试fold fit，heldout估W和Y矩。Gaussian/Q/score选择只用TRAIN/VAL-A density NLL、Stein identity residual（对独立已知probe g，E[g S2] vs E[H_g]，含weighted项）、calibration与方差；不能用T。高阶score误差会直接偏置M，不能假装用cross-fit自动无偏。对X联合高维不稳定时以低维预先固定ψ组的条件密度/设计密度分层，注明目标改变。小组ESS不足则invalid。记录weight tails、finite、截断比例、密度支持及heldout residual；截断改变estimand，原始与稳健版分开。

### A3 Compact weak form：不用估计密度的导数
固定TRAIN中真实V锚点、半径h，选择 C^2 compact bump B_j(v)（例如 (1-||A(v-c)||²)_+^4），其值及一/二阶在边界适当消失。取已知光滑目标 r_j φ_j = B_j(v) ψ_l(x) r_X(x)，r_X可为实际完整bank均权或预先固定连续参考，按需要归一积分。则
M_jl = E_q[Y H_v B_j(V) ψ_l(X) r_X(X) / q(V,X)]。
这是真正绕开NN、score导数和逐点H的路线，仅需q的值或合法设计概率。可用 q_V×q_X|V、GMM/KDE或对已知设计用解析概率，先检查positivity；q很小处不外推；自归一化、density floor、clip分别标偏差，不称精确。对连续X高维可取 μ 为 q_X边际（只对V求导），使用条件q(V|X)；条件分布模型必须按真实观测估计。若X与V独立且相同题库，可直接按被试平均Y ψ(X)乘 H B/q_V。
h按局部点云半径（KNN 64/128/256/512），中心数量16/32/64/128，宽度倍数 .75/1/1.5/2；球形与旋转等变的局部协方差椭球。中心与权重由训练数据固定，不能旋转后重选。比较全局 Gaussian bump（边界衰减须核验）与compact；对B积分解析或高精度QMC核验。使用常数/线性/二次已知probe检测边界、权重及尺度偏差；估计不是逐点H，若想估局部平均则报告B有效体积。
A3b 连续X混合二阶：W_vx=∂_v∂_x(rφ)/q；同样 IBP 估 UX，只有X真正连续且目标和边界合法时才做；若X discrete/fixed bank 用M(G)的刺激对比、或各bank行UU矩，不能叫UX导数。梯度G弱形式为 -E_q[Y ∂_v(rφ)/q]。对常数函数/线性函数检查符号。对离散因子和连续因子分开，不人为生成反事实X。

### A4 Riesz/矩平衡版本：不显式求密度或score
这是A2/A3的独立估计器。给定固定目标函数线性泛函 L_ab,j(g)=E_μ[φ_j ∂_ab g]；在同观测分布下求权重函数 w(V,X) 使 E_q[w g]=L(g)。用已知光滑probe b_l (常数、线性、完整二三阶多项式、RFF、splines)，其导数可解析或AD（不是对真实响应求导）。
在TRAIN nuisance fold拟合 w=a^T b：解 (G_b+λ P)a=d，其中 G_b=E_q[b b^T]、d_l=L(b_l)，λ=0,1e-6,1e-4,1e-2（相对Gram尺度），用稳定SVD/QR，报告rank、残差及ESS。若μ=q，d可直接样本平均φ∂²b；若μ已知其他测度，用固定积分样本/权重。分组X的basis包含交叉项，避免只估边际。用独立probe/heldout subjects检验矩平衡；所有w与basis只用V/X，不fit Y。M=E_heldout[Y w]。有限probe空间只能保证对其精确，不保证任意m；谱截断、regularization bias要报告。可选最小范数权重与稳健moment balancing。与A2/A3比较，若w估计稳定而密度score不稳定，这是明确机制区别。
A4-aug另开：以cross-fit m0（从TRAIN真实Y拟合，不用Decoder）构造 L(m0)+E_q[(Y-m0) w]，用独立fold评估并检查两项。w正确时修正响应估计误差；m0正确时残差期望为0（需L定义、支持和导数存在）；有限样本及导数误差仍可能存在。记录为D-aug，不与A1–A4纯矩统计混称。binary logit扩展需链式/非线性泛函额外nuisance及截断敏感性，若不可可靠估计就留p主线。

### A5 多权重矩阵、Parseval能量与旋转
对目标μ共同的每个H元素 f_ab=H_ab m，选有限测试基 Φ=(φ_1,...,φ_J)，矩向量 M_ab,j=E_μ[φ_j f_ab]，Gram G_Φ=E_μ[ΦΦ^T]。如果φ正交归一，sum_j M_ab,j² 是 f_ab在该子空间的L²能量；一般满秩Gram，投影能量=M_ab^T G_Φ^-1 M_ab；奇异用预注册rank阈值的伪逆，ridge则不再是精确投影。有限基的总体投影能量≤总体完整能量；估计有噪声时不保证这个不等式。完整基且平方可积，J→∞才有Parseval等式。不把几个weighted mean的平方当完整逐点Hessian energy。
实现：
- A5a 常数、X-only ψ，捕捉不同刺激下的平均曲率；按fixed bank完整列或真实X basis聚合。
- A5b φ(V)×ψ(X)完整总阶Hermite/polynomial 0–2,3，独立中心compact/RBF 16/32/64，RFF 16/32/64/128；完整Gram或固定正交化，不按R旋转时重新拟合basis。basis维度控制在有效独立被试数可支持范围；不能仅按trial数选J。
- A5c 正交化加权矩 M̃_j=∑_l (G_Φ^-1/2)_jl M_l。vec每个矩为h_j，cache C=∑_j h_j h_j^T，或直接 G_Φ^-1 交叉收缩；不同X块与G、UX保留独立。R下 M_j(R)=R M_j R^T；先旋转signed后平方；G/UX按对应张量变换。
- A5d 独立subject A/B估同一组矩，basis/Gram及nuisance来自独立C训练fold并固定；C_cross=1/2 sum_j(h_Aj h_Bj^T+h_Bj h_Aj^T)。仅独立且估计近无偏时减少平方噪声正偏。复用共拟合的密度或冻结Z内生性仍有偏，记录条件独立性。负能量/非PSD如实保留；raw cross、naive square、shrink PSD敏感性。多fold重排与subject bootstrap，报告SE、CI、SNR、最大权重、ESS和正负抵消比例。不同基用Gram conditioning及blind probe稳定性选，不能用真实T。
- A5e 与冻结Decoder比较同弱泛函只在跨轨道诊断F中：把Y替换为f_D(V,X)（binary用p）计算同权重矩；也对F的逐点导数用同μ直接积分（可支持时）；两者不同则score/边界/支持有问题，D vs F差异可能来自f_D≠m或噪声。严禁这个比较反向用于D盲选择。
- A5f 旋转目标：signed AJD offdiag、self-only、self/offdiag相对比例、完整二阶energy稀疏、G/UX列行稀疏、跨X矩阵的功能分工、历史SL0及其negative/crossfit合法版本。至少单独跑A1–4及A5的固定组合；不要仅选一个方向最大曲率的特征向量就声称所有轴可识别。a*b反例、全H=cI、线性H=0必须被验收。A5目标可含G/UX，否则线性模型缺二阶信息时会flat；融合事先登记。
A6 pilot到正式：所有核心A1–5在30模型先跑低成本P0（完整分母），用纯盲criteria筛选；保留各家族冠军及固定Gaussian baseline；P1/全数据C和VAL-D重估；D独立最终R。对高维q失败必须完成至少A1、A4及可用的A3；不把错设Gauss视为有效H。若A矩稳定而旋转失败，优先增加基覆盖/刺激条件信息、识别强度检验，不直接回到Decoder。直接路线的阶段结果须单独README表格，T0/T1分别报告。

## 3. DSC-B：局部数据支持与分辨率（多维实际观测）
输入只用V/X/sid和必要的训练残差估计（按轨道权限）。固定bank：对V取邻域，X每次取真实bank完整条件；随机X：每锚点(v,x)使用实际联合行，结合V-neighbor subjects和X-neighbor trials，分开报告V和X覆盖及联合覆盖。大量trial不提高独立V数。X高维距离用TRAIN中心/尺度、固定真实坐标；可用局部协方差Mahalanobis数值预条件但把系数还原，不能修改最终U。离散X按合法类别分组。
每个锚点记录：
- KNN半径和方向覆盖，独立被试 K∈{32,64,128,256,512,1024}；X局部trial cap/每被试最少支持，K_joint及ESS_s=(sum_s w_s)^2/sum_s w_s²。
- 局部协方差特征值/秩，完整二次设计 b=[1,Δv, vech(ΔvΔv^T)] 或联合(v,x)，参数数目 (d+1)(d+2)/2；标准化后最小奇异值、条件数、拟合残差；验收阈值从synthetic盲校准，初始rank full、condition<1e6、ESS_s≥max(2k+5,32)且对完整局部模型另要求ESS与参数规模比；不硬把trial独立ESS替代subject。
- 方向端点/局部凸包或杠杆值、kNN距离分位、密度比，支持mask严格/宽松两组预注册。局部点云不能支撑的方向不估，不能补零；完整H需要足够方向，部分H仅作另定义投影目标。coverage按原全锚点权重；报告95%/80%等支持敏感性，不因难模型少而更改成功阈值。
- 估计误差上界/放大因子：对微分权重 w，||w||_1 控制bounded function error，||w||_2或cluster covariance控制噪声；Taylor remainder随点距和阶数增加。盲估误差尺度从TRAIN bootstrap/独立代理差异/VAL残差，不把Bernoulli noise或平均NLL直接当uniform epsilon；给定若干经验噪声水平只称sensitivity。
尺度选择规则预注册：S1最小满足support+rank+noise阈值；S2相邻尺度矩差小于联合SE（Lepski-style，多尺度比较校正，非保证一致）；S3盲估bias-variance proxy最小；S4多尺度等权/可靠性权重共识。比较固定h（历史）和固定K。真实尺度 h_s 随点变化但固定R前，所有R复用同一个mask；跨尺度公平对照另报共同mask，不能只展示最有利子集。随机X高维无法支持完整H时，报告失败并用固定bank/条件基估计不同estimand（不代替主全30）。

## 4. DSC-C：冻结Decoder的真实点云微分（不重新训练）
C1 meshless：固定锚点 a=(v,x) 及实际邻居点 a_i，D为目标偏导。完整总阶≤m多项式基 b_l，定义 P_il=b_l(a_i-a), d_l=D b_l(0)。解 min_w w^T A w 或 sum_i |w_i| dist_i^m s.t. P^T w=d；A含距离惩罚/噪声协方差，QR/SVD求解。m=2/3（m=4仅低维可行）；lambda ridge只能作为近似并报moment residual。H_hat=sum_i w_i f_D(a_i)。固定bank用真实邻近V同完整x；随机X用实际联合点并检查支持，不查询缺乏支持的V-X组合。导数权重共享可复用，记录norm、bias/variance proxy。多项式精确测试必须通过。
C2 局部二次/三次 WLS：在实际点的f_D值fit a+b^TΔ+1/2 Δ^T HΔ+...，核K tricube/Gaussian/compact；K和h来自B。对固定x，d_z=4时15个系数；联合d=10时66个系数，不认为有M条trial即可识别。真实Y直接local likelihood是Lab14对照，不重做全网格。正交等变核/完整多项式基，若ridge惩罚必须按对称张量Frobenius而非不等权monomial系数。
C3 数据支持方向差分：在原frame固定方向 v_j（canonical + 预注册Haar directions），用中心差分 directional curvature d_j=[f(a+h_j v_j)-2f(a)+f(a-h_j v_j)]/h_j²；h_j按B双侧支持选，非对称h用正确不等距公式并报截断阶数。由 d_j≈v_j^T H v_j 做完整symmetric weighted regression求H，至少k(k+1)/2独立方向、rank/condition验收；同一H矩一次估计再旋转。不同方向不同h估的是不同尺度，不保证存在单一H，必须记录一致残差，若不一致标directional-contrast feature而非H。
C4 SmoothHess：固定Σ>0，η∼N(0,Σ)，H_Σ=E[∇ f(a+η)(Σ^-1η)^T]（sym），或仅function values E[f(a+η)((Σ^-1η)(Σ^-1η)^T-Σ^-1)]；antithetic、control variate、QMC/MC 64/256/1024。Σ=σ²I（σ .05,.1,.25,.5,1 pooled SD控制）与B的局部协方差形状（特征值floor、σ随数据支持）。同一中心Σ冻结；不把位置依赖kernel的导数项漏掉后称全局平滑函数H。高斯有无限支持；记录超出支持概率/样本比例。若截断/拒绝扰动，原Gaussian Stein等式不再直接成立；用规范化光滑compact kernel K 的H积分或C1/C2，边界项正确，另标estimand；禁止删除样本仍套原公式。
C5 混合UX/G：用joint stencil或在相同V邻域对真实相邻连续X估计；若固定离散bank，用真实刺激对比的G，而不是把题号求导。缓存原frame signed Hessian/gradient，估计耗时与rotation分开。比较AD、历史固定FD、C1–4的跨尺度稳定性、F函数值及弱矩一致性（匹配测度）。若真实局部支持不足以估全H，invalid而非伪造。

## 5. DSC-D：预测等价约束下的最小粗糙度
固定Z，冻结原NP只读。P1 distill f_D（真实支持内query），P2 supervised Y（binary Bernoulli NLL/continuous合理likelihood），P3 residual/混合目标（原logit + 新残差，或混合loss）。三轨训练/选择数据明确；不要用真值derivative。候选小光滑MLP tanh/softplus、RFF ridge低频、tensor spline/GAM（说明结构偏好）、全对称多项式ridge；同容量control、无惩罚control、历史W6D同配置control。
定义粗糙度 J_m=E_μ||D_v^m f||_F²，m=2,3,4；另有UX/全联合各向同性块、H variation（H(v+δ)-H(v)的平方除尺度²）、方向随机Hutchinson估计、高频残差能量。各项尺度通过TRAIN固定响应/坐标单位归一化，整块Frobenius保持正交不变。二阶会缩小真实曲率，三阶允许常数H，四阶允许更复杂低阶结构；都可能消去真实非线性。计算高阶AD昂贵时用已验收有限差分/方向导数，只称相应粗糙度近似，记录方差。采样点必须来自B支持，不能在任意域外惩罚。
盲约束优化：min J_m(f) s.t. L_A(f)-L_A(f_D)≤δ（per-observation subject equal）；另外 distillation track要求在支持域内f与f_D输出偏差≤预定容差。实现 λ路径 (0,1e-6,1e-5,1e-4,1e-3,.01,.1,1; 每项按尺度归一) 或 primal-dual/augmented Lagrangian。真实TRAIN Y优化，VAL-A只用于选择候选，不能反向直接fit VAL-A。非劣效门槛初始网格：δ_NLL=max(1e-4, .002/.005/.01 × abs(baseline NLL))；连续比较归一化MSE .002/.005/.01×baseline或相应NLL；另严格δ=0点估敏感性。报告按被试paired bootstrap单侧95%上界是否≤δ（多个候选的选择不确定性在独立VAL-D核验），以及点估规则。binary附加Brier/calibration与预测分位误差；distill比较logit/prob输出误差分位与均方。不能把平均预测非劣效写成逐点相等，不能把验证约束称真函数误差界。
在VAL-A可行候选中选择J最小者（固定规则），VAL-D只独立验证/复评，不调λ；失败为infeasible/uncertain，不放宽δ。另画完整Pareto NLL vs roughness vs锁后H/R恢复。P1与P2差异分辨近似误差、观测估计与结构偏置；新模型预测更好但不满足同一distill目标可另报，不冒称预测等价。只训练独立代理，禁止写原NP checkpoint。高阶惩罚可能诱发输出尺度规避，统一f单位并测实际NLL。若W6D同类校正已证实无提升，不能只重复；本波新增的核心是显式约束、真实支持粗糙度、高阶而非直接二阶压缩。

## 6. DSC-E：坐标弯曲及响应流形的二阶几何
给定同一真实X panel x_1..x_J，F(v)=(f(v,x_j))_j，权重W固定为reference X分布。固定bank可直接用所有真实行，random-X要求相同X在邻域有支持；每个anchor若mask不同先固定并在局部邻域使用一致列，不能对R变化。J_F∈R^(J×k)，H_F[a,b]∈R^J。若F(v)=G(T(v))、T局部光滑可逆：
J_F=J_G J_T；
H_F[a,b]=H_G[J_T a,J_T b]+J_G H_T[a,b]。
加权切空间投影在 W^(1/2)坐标中 P=J_w J_w^+，J_w=W^(1/2)J_F；法向 B_ab=(I-P)W^(1/2)H_F[a,b]。当J_T可逆、切空间正确、估计准确，J_G H_T项被投影消去；剩余B仍受J_T的局部混合和尺度影响，不能保证恢复T的固定正交轴。秩不足/近退化、有限X覆盖、m=E[Y|V,X]并非确定G(T(V))时结论更弱；ridge投影不是精确幂等投影，单独报。
E1 估G/UU/UX用C的固定/自适应估计，比较F/P；对同锚点同reference X的J和H一起估。SVD rank阈值相对最大奇异值 1e-6/1e-4/.01，记录rank、condition、normal energy fraction、P²-P、P J_w残差。J≤k或normal全零不算成功。训练子样本/代理独立估J、H做敏感性；投影误差会制造法向曲率。
E2 分别缓存normal、tangent、total H的signed Gram；R前投影不变（J_w R^T span相同），R下B按两个latent index旋转。比较offdiag/self/SL0、跨X对比、G metric J^T W J、metric variation、normal + UX/G融合。normal估计可能剥除真正的模型结构，必须有total/tangent控制；normal与切向能量正交分解验收。
E3 连接校正诊断：Γ_ab=J_w^+ W^(1/2)H_F[a,b]；它是局部最小二乘切向系数，不能直接叫真实T的warp或无条件Christoffel symbol。比较Γ的变化、可积性残差、局部Jacobian metric anisotropy及沿不同X组重复性，用于判断曲率是否主要沿切空间。仅作统计量，不用Γ改变Z或输出非线性坐标。任何局部frame方案仅作为旋转不变/等变结构估计，最终R必须全局正交。
E4 locked eval-only：T→V拟合与V→T的affine、低阶弯曲、真函数+映射、观测条件平均各自比较；TRAIN fit，TEST只评价。synthetic known warp核验投影确实消除坐标二阶项但Jacobian混合仍可改变目标。实验中若normal曲率对弯曲更稳却恢复不提高，拒绝“弯曲消除足以恢复轴”的假设。禁止把诊断T→V拟合所得局部frame带回盲算法。

## 7. DSC-F：识别强度、指标与盲搜索
对一组对称矩阵 M_j，若存在共同正交对角化且每对轴的对角签名差至少一个非零，才有理想情形下的符号/排列唯一性。对于近似AJD，计算盲最优R的 pairwise separation Δ_ab=∑_j w_j((R M_j R^T)_aa-(R M_j R^T)_bb)^2、offdiag残差、bootstrap扰动、局部Givens目标曲率及near-minimizer spread；Δ不是一般非对角指标的充分唯一性证明。另用固定Haar probe和全局k2密网格，局部曲率不是全局识别。用真实R*对比只在锁后。
注册loss：
F01 weighted AJD offdiag sum squares；F02 diag/self energy（与F01相反结构假设）；F03全块energy sparse rational/exp SL0；F04 fractional Lq q=.1/.25/.5，entropy/Gini；F05 X条件下G/UX的列稀疏及行功能分工；F06 G/UU/UX、normal/tangent/total、多个尺度的固定组合；F07 对每个矩/块的整体SNR、heldout reproducibility、Δ盲权重；F08跨尺度目标共识/稳健max或softmax（温度固定 .05/.2）；F09弱形式有限基投影/不同X组矩与直接原始统计矩对照。每类至少一个简单预注册固定值，全30先跑。历史SL0 c=.003,.01,.03,.1,.3；只对合法非负能量应用，cross-fit负值另用signed objective或显式PSD敏感性，不能悄悄截断。各块除以旋转不变总能量，near-zero/flat单报；offdiag全块总和不包含重复计权错误。各模型均使用相同选择规则，不能用T训练model selector。
可选理论对照：若 f(v,x)=∑g_i(v_i,x)，真实坐标UU diagonal，但若多线性相互作用，offdiag-only会反向；若梯度跨X可分，可能有额外识别信息。任何共识失败需要区分目标函数偏好、估计方差、优化。对D，所有估计、指标权重、selector只读D的盲数据，不能借用F/P的h或排名。联合D/F/P另立配置，不作为A成功。
盲复评：TRAIN cache+共享Haar/Givens搜索→VAL-A选择估计器配置（支持/预测/score residual/稳定性）→锁定配置→VAL-D同目标重新估矩、同基/尺度规则、固定候选R重排序，选一个R（tie预设规则）。如果D估计对象与TRAIN不同，不声称独立重复；记录差异。hash lock后才读T评价。T0从全panel开发找到也必须锁定一个完整算法，包括估计器、参考测度、basis、选择规则、所有阈值、search及budget；T1重新运行270及VAL-D唯一部署，不按真值选seed。

## 8. 默认预算、任务表及优先安排
在DSC-00实际benchmark后统一按资源调整，预注册原因；以下是初始预算而非已经运行的任务：
stage | subjects (TRAIN) | trials/subject | V anchors | X | D basis | search
smoke | 128 | 32 | 8 | 8–16 | 4–8 | identity+8 Haar
P0 | 512 | 64 | 16 | 32/actual bank subset128 | 16–32 | identity+64 Haar+pair sweeps
P1 | 2048 | 128 | 32–64 | 64/full bank | 32–64 | 128 starts,3 refine; k6 512/5
C | all | all/validated common cap | 128 | 128/full bank | selected 64–128 | historical S0
VAL-D | independent available subjects | all/validated cap | 128–256 | same reference | same fixed basis/rule | rerank finalists
CONFIRM | fixed C & D | fixed | fixed | fixed | fixed | seeds31,73,101 cross product
真实fixed bank正式优先全bank；pilot统一预选行，不按模型成功选择。抽样subject等权，所有candidate共享随机数、anchor IDs、fold、X行；预算不足仍保留30分母。初始A1–A4纯矩估计应尽快全30，A5矩缓存与不同metric共享；A1 Gaussian、A4 Riesz、A3 compact优先，不因高维score拟合慢阻塞整个A。B独立CPU完成support，再推进C。D高阶AD预算先profile，方向随机估计与小代理控制；E仅在相同X支持条件下运行，记录未满足项。所有主模型均尝试，而不是仅成功toy。不同估计器可以提前停止无效数学/数值配置但保留status，不能因T恢复差仅删个别模型。每波阶段性归档后继续。
旧S0 k2/3/4=400/8、k6=2000/30，S1=2000/40、10000/150（先读取实现确认计数意义）；k2 grid901/3601+refine，k≥3 Givens/Haar，旋转误差<1e-8。先cheap library，再分族refine；所有配置的same budget与near-minimum诊断。记录预计job数、完成数、最大内存、CPU/GPU、walltime；不能伪称跑过。

## 9. 源码结构、CLI与自动执行
新增（仅本lab路径）：
    metric_lab/15_data_supported_curvature/
      README.md
      EXPERIMENT_PLAN.md
      START_HERE.md
      EXPERIMENT_LOG.md
      README_RESULTS.md
      configs/{panel,registry,wave_plan,budgets,source_manifest}.json
      dsc/
        prepare.py io.py firewall.py frames.py splits.py weights.py
        direct/
          gaussian.py scores.py weak.py riesz.py basis.py moments.py
        support.py meshless.py localpoly.py finite_difference.py smoothhess.py
        proxies.py roughness.py noninferiority.py geometry.py
        tensor.py reliability.py identifiability.py metrics.py registry.py
        search.py jobs.py lock.py archive.py report.py
        eval_only/{oracle,bridge,recovery,diagnostics}.py
      tests/ (test_direct_identity, score, weak_boundary, riesz, parseval, crossfit,
              support, meshless, smoothhess, roughness, geometry, rotation, firewall, resume, archive)
      run.py
      run_all.py
      collect.py
      reports/<run-id>/
接口：prepare(source_root, output_root)->frozen separate payloads; fit(payload_train, config, seed)->State; feature(State, R)->FeatureSet; loss(FeatureSet, metric)->scalar/status; search(State, fixed rule, seed, budget)->R/finalists/trace; lock(blind expected jobs, file hashes, source/registry hashes); evaluate(lock, eval_only)->results。State/FeatureSet记录track/channel/reference/estimand/basis/Gram/signed moments/energy/coverage/ESS/SE/negative mass/validity。cache key包括data/frame/scaler/measure/basis/support/estimator/split/seed/config/code hash，resume校验。
CLI是待实现合同（不得未实现就说已运行）。独立worktree root，现有py11可用才用；新依赖用本lab独立环境：
    python -m unittest discover -s metric_lab/15_data_supported_curvature/tests -v
    python metric_lab/15_data_supported_curvature/run.py prepare --source-root "<frozen outputs>" --output-root "<Lab15 output>"
    python metric_lab/15_data_supported_curvature/run_all.py --wave DSC-00 --run-id DSC00 --phase all --jobs 2
    python metric_lab/15_data_supported_curvature/run_all.py --wave DSC-A --track D --run-id DSCA01 --phase all --jobs 2
    python metric_lab/15_data_supported_curvature/run_all.py --wave DSC-B --run-id DSCB01 --phase all --jobs 2
    python metric_lab/15_data_supported_curvature/run_all.py --wave DSC-C --track F --run-id DSCC01 --phase all --jobs 2
    python metric_lab/15_data_supported_curvature/run_all.py --wave DSC-D --track P --run-id DSCD01 --phase all --jobs 2
    python metric_lab/15_data_supported_curvature/run_all.py --wave DSC-E --run-id DSCE01 --phase all --jobs 2
    python metric_lab/15_data_supported_curvature/run_all.py --wave DSC-F --run-id DSCF01 --phase all --jobs 2
    python metric_lab/15_data_supported_curvature/run_all.py --wave CONFIRM --run-id DSCconfirm01 --lock-from "<fixed candidate>" --seeds 31 73 101 --search-seeds 31 73 101 --budget S0 --jobs 2
    python metric_lab/15_data_supported_curvature/collect.py --run-id DSCA01 --verify
支持 --source-root --output-root --phase blind/evaluate/archive/all --stage --track --frame --channel --model --metric --estimator --seeds --search-seeds --budget --jobs --memory-gb --resume --dry-run --no-push --lock-from；--wave auto依据ledger、failure分类、剩余资源进行合法下一步。D命令单独启动无NP环境/无checkpoint输入，测试它能独立运行。smoke不同run-id或cache fidelity；phase blind绝不读T；phase evaluate严格SHA锁；archive可partial。每波/每job原子保存，支持Windows中断、日志和重启。所有预期job在ledger中，异常不可静默丢行。
## 10. 归档、结果和失败驱动迭代
执行 README 第7节的完整自动保存。每波额外输出：
A：weak_moment_diagnostics.csv（M、basis、Gram rank、score residual、权重矩范数、ESS、CI、有效目标、negative energy、重复性）、direct_only_recovery.csv、weighted_vs_unweighted.csv、raw_vs_corrected_moments.csv、basis_truncation_curves.png、per-X matrices；
B/C：每anchor的support mask/neighbor IDs/h/condition/||w||1/||w||2、scale diagnostics、AD vs finite vs meshless vs smooth曲线、coverage-vs-error、matched-panel Gram；
D：每个λ与约束的Pareto、VAL-A选择与VAL-D非劣效CI、train logs、roughness、distill误差；
E：normal/tangent/total trace、rank、Γ残差、同一R的loss曲线、geometry_rank.csv；
F：identifiability.csv（Δ_ab、gap、bootstrap direction variance、near-optima）、all30 fixed/deploy/seed/UT、跨轨道ablation。
必须自动汇总 all30 fixed coverage、最佳3个不同配置（真实运行对应UT；事后挑选标记）、原AD/历史control/新估计同指标对照、A8L/A10/A10L/A11L重点解释及其他全部失败。每波生成key.zip和checksum，append EXPERIMENT_LOG/ledger，重建 README_RESULTS，再commit/push本lab小报告到独立实验分支。不能覆盖旧失败。
诊断决策树：
1. A的score/权重/边界probe失败→换估计原理（A3/A4、低维参考、基/支持），不是增加旋转网格；矩稳定但global平均抵消→增加条件X/局部权重/基投影；矩可靠但R不识别→F的识别强度/结构反例。
2. B支持不足→报告不可估的方向/区域；缩小目标或条件基须另命名estimand，不能偷偷丢难样本。C较AD改善但仍不能恢复R→检查指标而非盲目平滑。
3. D预测约束不可行→报告；若可行且无提升→反驳高频噪声充分解释，转E/A/F；不要放宽非劣效阈值或修改生成模型。
4. E法向能量小、rank不足、Jacobian混合仍明显→报告局限，回到G/UX或direct统计，不将几何投影称唯一解。
5. oracle目标在真实轴也不优→结构原则/不可识别；真实轴更好但盲矩误差大→估计失败；盲loss更优但T失败且D稳定→目标/estimand偏差；优化预算增大才改善→搜索失败。多个原因可能并存。不能用已知模型公式专门写新loss；新规则应适用于未知模型。
6. 如果一个固定算法T0=30/30，冻结全部规则并T1；T1失败保留旧锁和结果，新的revision从头确认。若预算允许且仍有不同合理数学路线继续；遇到明确数据、权限、算力或理论边界，保存完整可恢复交接。禁止保证成功、无限循环或通过更改Z/生成器/阈值达标。

## 11. Agent启动指令（可直接复制）
请从零负责 mod-rot-4 的独立 Lab 15 — Data-Supported Curvature。完整阅读本目录README.md与EXPERIMENT_PLAN.md；核对Lab12–14的现有实现及实际运行状态。创建自己的Git worktree、branch、输出、cache、日志和锁，绝不干预历史任务。冻结30模型的数据、Z、NP checkpoint、坐标frame、恢复标准。首先完成DSC-00的数学/工程验收和重复实验审计。
优先实施DSC-A：完全不加载NP checkpoint/Decoder，从实际Z、X、Y直接估计平均二阶结构。依次实作Gaussian pHd、weighted Stein、非高斯score、compact weak form、Riesz矩平衡、多测试基及Gram/Parseval能量、cross-fit；分别检验不拟合响应函数的纯矩阵方法。不能只做普通平均Hessian或E[YZZ^T]，必须覆盖条件X、权重和抵消问题。独立在全部30模型盲搜并归档。并行进行DSC-B数据支持尺度诊断，随后实施DSC-C真实点云微分、DSC-D预测等价光滑代理、DSC-E坐标弯曲鲁棒几何、DSC-F识别强度及统一指标。A独立，不因其他路线失败而取消，不使用其他轨道的网络输出或选择结果。
不能只写代码或跑pilot；实际运行、盲锁定、独立VAL复评、锁后T评价、逐波自动保存ZIP、更新日志和结果README、提交推送独立分支。保持T0=同一算法30/30、T1=270/270及独立部署30/30。不能按T为单模型挑规则、删困难模型、换checkpoint或放宽门槛。根据失败证据继续新的合法假设；若遇到明确理论或资源边界如实停止并交接。所有未运行及失败项目必须保留，不得假报成功。
