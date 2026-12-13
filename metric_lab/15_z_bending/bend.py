"""Lab 15 diagnostics (uses the true parameters T; never a blind result).  Bend decomposition of U = Z R* into nested, TEST-scored layers."""
import itertools, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parent; WT = LAB.parents[1]; SRC = Path("D:/Projects/rotation/mod-rot-4/outputs"); OUT = WT / "outputs/metric_lab/15_z_bending"
PANEL = "C1 C2 C3 CR3 CR4 CR5 C1L C2L C3L CR3L CR4L CR5L A1 A2 A3 A6 A7 A8 A9 A10 A11 A1L A2L A3L A6L A7L A8L A9L A10L A11L".split()


def truth(toy): return np.load(SRC / "models/generate" / toy / "s1_generate__dataset.npz")["parameters"].astype(float)
def runs(toy, roots=None):
    """every saved latent of a toy: (beta, repeat, path)"""
    r = []
    for root in roots or (SRC / "nn", OUT / "nn"):
        for p in sorted((root / toy).glob("*/repeat*/s5_extract_z/latent.npz")): r.append((json.loads((p.parents[1] / "config.json").read_text())["beta"], int(p.parents[1].name[-2:]), p))
    return r
def main_run(toy): return min((r for r in runs(toy, [SRC / "nn"]) if r[1] == 1 and (r[2].parents[1] / "s9_2_rotation_sweep").is_dir() and not (toy == "CR3" and r[0] < 1e-4)), key=lambda r: r[0])


def terms(k, D): return np.array([a for a in itertools.product(range(D + 1), repeat=k) if 0 < sum(a) <= D])
def basis(S, A):
    P = np.stack([np.polynomial.legendre.legval(S, np.eye(A.max() + 1)[d]) for d in range(A.max() + 1)]); out = np.ones((len(S), len(A)))
    for j in range(S.shape[1]): out *= P[A[:, j], :, j].T
    return out
class Fit:
    """ridge (1e-6) least squares on TRAIN"""
    def __init__(s, X, Y): s.m, s.y = X.mean(0), Y.mean(0); C = X - s.m; s.b = np.linalg.solve(C.T @ C + 1e-6 * len(X) * np.eye(X.shape[1]), C.T @ (Y - s.y))
    def __call__(s, X): return (X - s.m) @ s.b + s.y


def oriented(T, Z, tr):
    """s9_2 frame, supervised orthogonal rotation (diagnostic oracle): U_i belongs to T_i"""
    V = (Z - Z[tr].mean(0)) / np.maximum(Z[tr].std(0), 1e-9); t = (T - T[tr].mean(0)) / T[tr].std(0); a, _, b = np.linalg.svd(t[tr].T @ V[tr]); R = a @ b; return V @ R.T, t, R


def decompose(T, U, tr, te):
    k = T.shape[1]; S = 2 * (T - T.min(0)) / np.ptp(T, 0) - 1; A = terms(k, 5 if k <= 4 else 3); X = basis(S, A); n = (A > 0).sum(1); lin = A.sum(1) == 1; rows = []; r2 = lambda p, u: 1 - ((u[te] - p[te]) ** 2).mean() / u[te].var()
    full = Fit(X[tr], U[tr])(X); line = Fit(X[tr][:, lin], U[tr])(X[:, lin])
    for i in range(k):
        own = lin | ((n == 1) & (A[:, i] > 0)); u = U[:, i]; v = [r2(line[:, i], u)] + [r2(Fit(X[tr][:, c], u[tr])(X[:, c]), u) for c in (own, n == 1)] + [r2(full[:, i], u)]
        rows.append(dict(axis=i, linear=v[0], own=v[1] - v[0], cross_add=v[2] - v[1], cross_int=v[3] - v[2], rest=1 - v[3], cross=v[3] - v[1]))
    return rows, line, full


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); rec = []
    for toy in PANEL:
        T = truth(toy); main = main_run(toy)[2]
        for beta, rep, p in runs(toy):
            z = np.load(p); tr, te = z["train_ids"], z["test_ids"]; Z = z["z"].astype(float); U, t, R = oriented(T, Z, tr); rows, *_ = decompose(T, U, tr, te); sd = Z[tr].std(0)
            for r in rows: rec.append(dict(toy=toy, beta=beta, repeat=rep, main=p == main, k=T.shape[1], sd_min=sd.min(), r_own=abs(np.corrcoef(T[te, r["axis"]], U[te, r["axis"]])[0, 1]), **r))
        print(toy, flush=True)
    d = pd.DataFrame(rec); d.to_csv(LAB / "results_bend_all_runs.csv", index=False, float_format="%.5f"); m = d[d.main].groupby("toy", sort=False)[["linear", "own", "cross_add", "cross_int", "rest", "cross"]].agg("mean"); m["cross_max"] = d[d.main].groupby("toy").cross.max(); print(m.round(3).to_string())
