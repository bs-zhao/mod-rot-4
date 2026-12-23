"""新人入门：只用本文件夹的数据，不需要 outputs/，约半分钟。需要 numpy、pandas（画图另需 matplotlib）。

python quickstart.py               两部分都运行
python quickstart.py CR4L          第一部分换一个模型
python quickstart.py --plot        另外画 before_after.png

第一部分  真实结果：读一个模型的 T、Z 和最终方法找到的旋转 R，比较旋转前后与真实参数的相关。
第二部分  方法演示：现场模拟一个小数据集，用几十行代码从头找到旋转。它是最终方法的简化版：
          省去神经网络（直接用混合过的 T 加噪声当 Z），反应面用二次多项式，搜索步骤更少。"""
import sys
from itertools import combinations, permutations
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent


# ---------- 打分：唯一用到真实参数 T 的地方 ----------
def abs_corr(T, U): k = T.shape[1]; return np.abs(np.corrcoef(T.T, U.T)[:k, k:])                       # 行 = 参数，列 = 轴


def match(C):
    """给每个参数配一个轴，使平均相关最大；返回重排后的矩阵和是否达到粗略标准"""
    k = len(C); p = max(permutations(range(k)), key=lambda p: sum(C[i, j] for i, j in enumerate(p))); C = C[:, p]; d = np.diag(C); off = C - np.diag(d)
    return C, bool((d > .55).all() and (d > np.maximum(off.max(0), off.max(1))).all())


def show(title, C, names):
    C, ok = match(C); off = C - np.diag(np.diag(C))
    print(f"\n{title}\n" + pd.DataFrame(C, names, [f"轴{i + 1}" for i in range(len(C))]).round(2).to_string())
    print(f"平均对应相关 {np.diag(C).mean():.2f}，最大非对应相关 {off.max():.2f}，粗略标准：{'通过' if ok else '未通过'}")


# ---------- 第一部分：真实结果 ----------
def load(model, run="keep0"):
    """测试被试的 T，旋转前的 Z，旋转后的 U = R·(Z / 各轴标准差)"""
    d = pd.read_csv(H / f"toy_models/subjects/{model}.csv.gz"); Z = d.filter(regex=r"^Z\d+$").to_numpy(); Z = Z / Z.std(0); T = d.filter(regex="^T_"); test = (d.split == "test").to_numpy()
    r = pd.read_csv(H / "lab14/final_method_rotations.csv").query("model == @model and run == @run"); k = Z.shape[1]; R = r.R.to_numpy().reshape(k, k)
    return T.to_numpy()[test], Z[test], Z[test] @ R.T, [c[2:] for c in T.columns]


# ---------- 第二部分：方法演示 ----------
def simulate(n=2000, trials=100, seed=1):
    """C1L：Y = b1 + √3(b2·x1 + b3·x2 + b4·x3) + 噪声。Z 是 T 乘一个随机旋转再加噪声，代替神经网络的输出"""
    g = np.random.default_rng(seed); T = g.normal(0, .5, (n, 4)); X = g.uniform(-1, 1, (n, trials, 3)); eta = T[:, :1] + 3 ** .5 * (X * T[:, None, 1:]).sum(-1)
    Y = eta + g.normal(0, eta.std() / 2, eta.shape); Q = np.linalg.qr(g.normal(size=(4, 4)))[0]; Z = T / .5 @ Q.T + g.normal(0, .2, (n, 4)); return T, X, Y, (Z - Z.mean(0)) / Z.std(0)


def curvature(Z, X, Y, n_anchor=300):
    """用 (Z, X, Y) 拟合 Y ≈ Σ C[a, b]·(Z 的二次多项式)_a·(1, x1, x2, x3)_b，返回对 Z 和 X 的导数。不用 T，也不用网络"""
    n, k = Z.shape; pairs = [(i, j) for i in range(k) for j in range(i, k)]
    P = np.column_stack([np.ones(n), Z] + [Z[:, i] * Z[:, j] for i, j in pairs]); F = np.concatenate([np.ones(X.shape[:2] + (1,)), X], -1)
    G = np.einsum("sa,sbc,sd->abdc", P, np.einsum("stb,stc->sbc", F, F), P, optimize=True); m, b = P.shape[1], F.shape[2]
    C = np.linalg.solve(G.reshape(m * b, m * b), np.einsum("sa,stb,st->ab", P, F, Y, optimize=True).ravel()).reshape(m, b)
    A = Z[:n_anchor]; g1 = np.repeat(C[None, 1:k + 1], len(A), 0); g2 = np.zeros((k, k, b))
    for (i, j), c in zip(pairs, C[k + 1:]): g1[:, i] += A[:, [j]] * c; g1[:, j] += A[:, [i]] * c; g2[i, j] += c; g2[j, i] += c
    return g1, g2                                                                                          # (取点, 轴, 刺激项)、(轴, 轴, 刺激项)


def soft(E): q = E / (E.sum(-1, keepdims=True) + 1e-300); n = q.shape[-1]; return (q / (q + .03 / n)).mean(-1)   # 软 L0："不接近 0 的格子"占多少


def score(R, g1, g2, var_x=1 / 3):
    """最终指标 FC[UX.RWGL|UU.GL.S0.03]，越小越简单"""
    D = np.einsum("ia,nab->nib", R, g1); UX = (D[..., 1:] ** 2).mean(0)                                    # UX[i, j] = E (∂²g/∂U_i∂x_j)²
    w = np.r_[1, [var_x] * 3]; UU = (np.einsum("ia,abm,jb->ijm", R, g2, R) ** 2 @ w); slope = (D ** 2 @ w).mean(0).sum()     # UU[i, j] = E (∂²g/∂U_i∂U_j)²
    m = UX.sum(1); rwgl = .75 * (m / m.sum() * soft(UX)).sum() + .25 * soft(UX.ravel()); c = UU.sum() / (UU.sum() + slope); return (rwgl + c * soft(UU.ravel())) / (1 + c), UX


def search(g1, g2, k=4, starts=2000, keep=4, seed=1):
    """先试很多随机旋转，再从最好的几个出发，每次只转两个轴，逐步细化"""
    g = np.random.default_rng(seed); f = lambda R: score(R, g1, g2)[0]; Q = [np.linalg.qr(g.normal(size=(k, k)))[0] for _ in range(starts)]; v = [f(R) for R in Q]; best = []
    for s in np.argsort(v)[:keep]:
        R, low = Q[s], v[s]
        for span in (45, 15, 5, 1.5, .5):
            for _ in range(3):
                for i, j in combinations(range(k), 2):
                    for t in np.deg2rad(np.linspace(-span, span, 13)):
                        N = R.copy(); N[i], N[j] = np.cos(t) * R[i] - np.sin(t) * R[j], np.sin(t) * R[i] + np.cos(t) * R[j]
                        if (x := f(N)) < low: low, new = x, N
                    if low < f(R): R = new
        best.append((low, R))
    return min(best, key=lambda b: b[0])


def plot(models=("C2L", "CR4L", "A11L")):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(models), figsize=(3.1 * len(models), 6.2), layout="constrained")
    for c, m in enumerate(models):
        T, Z, U, names = load(m)
        for r, (V, lab) in enumerate(((Z, "before: |corr(T, Z)|"), (U, "after blind rotation: |corr(T, U)|"))):
            C, _ = match(abs_corr(T, V)); a = ax[r, c]; im = a.imshow(C, cmap="Blues", vmin=0, vmax=1); a.set_title(f"{m}\n{lab}", fontsize=9)
            a.set_yticks(range(len(C)), names, fontsize=8); a.set_xticks(range(len(C)), [f"{'ZU'[r]}{i + 1}" for i in range(len(C))], fontsize=8); a.tick_params(length=0); a.spines[:].set_visible(False)
            for i in range(len(C)):
                for j in range(len(C)): a.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if C[i, j] > .6 else "#333")
    fig.colorbar(im, ax=ax, shrink=.5, label="absolute correlation"); fig.savefig(H / "before_after.png", dpi=150); print("\n已保存 before_after.png")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; model = a[0] if a else "C2L"
    T, Z, U, names = load(model); print(f"=== 第一部分：{model} 的真实结果（{len(T)} 个测试被试）===")
    show("旋转前，T 和 Z 的相关（每个轴都是混合）", abs_corr(T, Z), names); show("旋转后，T 和 U 的相关（最终方法，找旋转时没有看 T）", abs_corr(T, U), names)
    print("\n=== 第二部分：在现场模拟的 C1L 上从头找旋转 ==="); T, X, Y, Z = simulate(); g1, g2 = curvature(Z, X, Y); s0, UX0 = score(np.eye(4), g1, g2); s, R = search(g1, g2); UX = score(R, g1, g2)[1]
    tab = lambda E, u: pd.DataFrame(E, [f"{u}{i + 1}" for i in range(4)], ["x1", "x2", "x3"]).round(2).to_string()
    print(f"\n旋转前的 UX 弯曲能量，分数 {s0:.3f}（到处都有值）\n{tab(UX0, 'Z')}\n\n旋转后的 UX 弯曲能量，分数 {s:.3f}（每个刺激只归一个轴）\n{tab(UX, 'U')}")
    show("旋转前", abs_corr(T, Z), ["b1", "b2", "b3", "b4"]); show("旋转后", abs_corr(T, Z @ R.T), ["b1", "b2", "b3", "b4"])
    if "--plot" in sys.argv: plot()
