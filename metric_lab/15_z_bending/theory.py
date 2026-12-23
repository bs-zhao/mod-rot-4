"""Z3: parameter-free prediction of the bend from the true formula and beta (diagnostic, uses T).
Linear-Gaussian optimum of  loss/beta + KL(q || N(0,I)):  q = N(m, S), S = (I + H/beta)^-1, aggregated posterior = N(0, I)  =>  m(t) = (I - S(t))^(1/2) t.
H(t) = per-trial curvature of the reconstruction loss in standardised-Gaussian parameter coordinates t.  With n trials of data the posterior mean of t shrinks by a further (I + (n F)^-1)^-1."""
from bend import *; sys.path.insert(0, str(WT / "models/src")); from modrot4.model_specs import get_spec; from scipy.stats import norm, rankdata
def gauss(T): return np.stack([norm.ppf((rankdata(c) - .5) / len(c)) for c in T.T], 1)
def curvature(toy, T, nx=300, seed=0):
    """E_x[w grad grad'] (N,k,k) in raw T units;  w = p(1-p) (choice cross-entropy) or 2/Var(Y) (MSE on standardised Y); also the per-trial Fisher information"""
    sp = get_spec(toy); g = np.random.default_rng(seed); d = np.load(SRC / "models/generate" / toy / "s1_generate__dataset.npz"); X = d["x"][np.sort(g.choice(len(d["x"]), nx, replace=False))]; N, k = T.shape; lo, hi = T.min(0), T.max(0)
    f = (lambda th: np.asarray(sp.logit(X, th)).reshape(len(th), nx)) if getattr(sp, 'classic', None) else lambda th: np.asarray(sp.logit(np.tile(X, (len(th), 1)), np.repeat(th, nx, 0))).reshape(len(th), nx); L = toy.endswith("L"); J = np.empty((N, nx, k)); h = 1e-3 * (hi - lo)
    for j in range(k): a, b = T.copy(), T.copy(); a[:, j] = np.maximum(T[:, j] - h[j], lo[j]); b[:, j] = np.minimum(T[:, j] + h[j], hi[j]); J[:, :, j] = np.concatenate([(f(b[i:i + 500]) - f(a[i:i + 500])) for i in range(0, N, 500)]) / (b[:, j] - a[:, j])[:, None]
    if L: v = np.var(d["logit"]) / .8; H = 2 / v * np.einsum("nxi,nxj->nij", J, J) / nx; return H, H / 2 * v / (np.var(d["logit"]) / 4), d["trial_counts"]      # noise variance s^2 = Var(logit)/4
    p = 1 / (1 + np.exp(-np.clip(np.concatenate([f(T[i:i + 500]) for i in range(0, N, 500)]), -40, 40))); H = np.einsum("nx,nxi,nxj->nij", p * (1 - p), J, J) / nx; return H, H, d["trial_counts"]
def predict(T, H, F, n, beta):
    t = gauss(T); k = T.shape[1]; S = np.argsort(T, 0); dTdt = np.stack([np.interp(T[:, j], np.sort(T[:, j])[40:-40:80], np.gradient(np.sort(T[:, j])[40:-40:80], np.sort(t[:, j])[40:-40:80])) for j in range(k)], 1); sc = dTdt[:, :, None] * dTdt[:, None, :]; I = np.eye(k)
    sq = lambda M: (lambda w, v: np.einsum("nij,nj,nkj->nik", v, np.sqrt(np.clip(w, 0, None)), v))(*np.linalg.eigh(M)); A = sq(I - np.linalg.inv(I + H * sc / beta)); G = F * sc * n[:, None, None]; B = np.linalg.solve(I + G, G)
    return t, dict(beta=np.einsum("nij,nj->ni", A, t), trials=np.einsum("nij,nj->ni", B, t), both=np.einsum("nij,njk,nk->ni", A, B, t)), A


if __name__ == "__main__":
    rec = []
    for toy in PANEL:
        T = truth(toy); H, F, n = curvature(toy, T); low = [r for r in runs(toy) if r[1] == 1 and toy in ("CR3L", "CR4L", "CR5L") and r[0] < main_run(toy)[0]]
        for beta, rep, p in [main_run(toy)] + low:
            z = np.load(p); Z = z["z"].astype(float); tr, te = z["train_ids"], z["test_ids"]; U, _, _ = oriented(T, Z, tr); rows, line, full = decompose(T, U, tr, te); a = (full - line)[te]; t, P, _ = predict(T, H, F, n.astype(float), beta); r = dict(toy=toy, beta=beta, cross=np.mean([q["cross"] for q in rows]), rms=a.std())
            for q, m in P.items(): V, _, _ = oriented(T, m, tr); rr, l, f = decompose(T, V, tr, te); b = (f - l)[te]; r.update({q + "_cross": np.mean([x["cross"] for x in rr]), q + "_corr": np.corrcoef(a.ravel(), b.ravel())[0, 1], q + "_rms": b.std()})
            rec.append(r); print(pd.DataFrame([r]).round(3).to_string(header=len(rec) == 1, index=False), flush=True)
    pd.DataFrame(rec).to_csv(LAB / "results_Z3.csv", index=False, float_format="%.5f")
