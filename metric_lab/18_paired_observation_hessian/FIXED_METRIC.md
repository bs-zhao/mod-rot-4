# 固定近似恢复规则

在 s9 坐标中 $V=Z$，在 s9_2 坐标中 $V=(Z-\bar Z)/s_Z$。行向量约定为 $U=VR^\top$，$R\in O(k)$。取冻结 Decoder 在真实 $(V_s,X_{st})$ 上的 $a_{st}=\nabla_v f$、$H_{st}=\nabla_{vv}^2 f$ 和合法连续刺激列的 $B_{st}=\nabla_{vx}^2 f$。二元模型输出为 class 1 减 class 0 的 logit，L 模型使用原始连续响应单位。刺激导数使用冻结 Decoder 原标准化尺度。每名训练被试权重相同，被试内实际试次权重相等。求和时 UX 某列只使用该列合法的试次，按该列的总权重归一。

对候选 $R$，计算 $G_i=\mathbb E[(Ra)_i^2]$、$A_{ij}=\mathbb E[(RHR^\top)_{ij}^2]$、$B^E_{ij}=\mathbb E_j[(RB)_{ij}^2]$。实现保存的是带符号导数的二阶矩，每次用矩阵收缩精确求这些能量。

令 $q=e/\sum_j e_j$，软稀疏损失为

$$
S_c(e)=\frac1n\sum_{j=1}^n\frac{q_j}{q_j+c/n},\qquad c=0.03.
$$

UX 块的第 $i$ 行总能量为 $b_i=\sum_j B^E_{ij}$。使用 $b_i>10^{-12}\max_j b_j$ 的活跃行。历史 RWGL 定义为

$$
L_{UX}=0.75\frac{\sum_{i\in I}b_i S_c(B^E_{i:})}{\sum_{i\in I}b_i}+0.25S_c(\operatorname{vec}(B^E)).
$$

历史 FC 中的纯二阶项以 $e^A=(A_{ii},2A_{ij}:i<j)$ 为稀疏能量向量。折成上三角后，非对角项的乘数保留完整 Frobenius 能量。定义

$$
w=\frac{\sum_{ij} A_{ij}}{\sum_{ij} A_{ij}+\sum_i G_i},\qquad
L_{FC}=\frac{L_{UX}+w S_c(e^A)}{1+w}.
$$

训练时计算 $w$ 和所有导数矩，再在验证时用验证被试的导数矩计算相同的几何损失。由于总能量在旋转下保持不变，$w$ 在每套矩内对所有候选 $R$ 相同。历史 FC 直接使用该权重。用于另一系指标 FZ 的 Haar 分数校准不参与 FC。

ZI 加入投影边际熵估计。对一个单位方向 $r$，记 $u_1,\ldots,u_n$ 为实际 TRAIN $V$ 的投影，$u_{(i)}$ 为排序值，$m=\lfloor\sqrt n\rfloor$，$s(r)=\operatorname{sd}(u)$。先用以下量拟合球面上的偶次齐次多项式 $\hat h$。

$$
h(r)=\frac1{n-m}\sum_{i=1}^{n-m}\log\left(\max\{u_{(i+m)}-u_{(i)},10^{-12}\}\frac{n+1}{m}\right)
-\log s(r)-\tfrac12\log(2\pi e).
$$

复用 Lab 14 的采样和正则化。用种子流 `[seed,61]` 采样至少 3000 个服从球面均匀分布的方向，方向数至少为特征数的八倍。选择单项式数不超过 500 的最大偶数次数，最高为 8。岭惩罚为 $10^{-8}$ 乘以各单项式列平方和的均值，最终在所有采样方向上拟合。训练得到的 $\hat h$ 和 $s(r)$ 在 VAL-A、VAL-D 固定复用。

$$
L_{FC+0.3ZI}(R)=L_{FC}(R)+0.3\sum_{i=1}^{k}\bigl(\hat h(r_i)+\log s(r_i)\bigr).
$$

用共享 Haar 起点与历史 S0 Givens 细化搜索 TRAIN 损失。二维使用 901 角度及区间细化。VAL-D 只在 TRAIN 候选中选择同一固定损失最低的一项。输出正交 $R$，在锁定后才计算恢复指标。

[实现](metrics_adapter.py) · [采样与矩缓存](paired_cache.py) · [复现命令](REPRODUCE.md)
