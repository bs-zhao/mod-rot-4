"""Z0: bend vs Lab 14 recovery;  Z2: bend vs beta;  Z1: bend field agreement between two trainings."""
from bend import *; from scipy.stats import spearmanr, mannwhitneyu
d = pd.read_csv(LAB / "results_bend_all_runs.csv"); m = d[d.main].groupby("toy")[["cross", "rest"]].mean(); m["cross_max"] = d[d.main].groupby("toy").cross.max()
g = pd.read_csv(LAB.parent / "14_direct_matrix_rotation/reports/DMR01/blind_recovery_all_runs.csv"); out = []
for c, q in g.groupby("metric"):
    f = q.groupby("toy").passed.mean()
    for x in m: r, p = spearmanr(m[x], f[m.index]); out.append(dict(metric=c, predictor=x, spearman=r, p_one_sided=p / 2 if r < 0 else 1 - p / 2))
o = pd.DataFrame(out); o.to_csv(LAB / "results_Z0.csv", index=False); print(o.round(3).to_string())
f = g[g.metric == "FC[UX.RWGL|UU.GL.S0.03]+0.3ZI"].groupby("toy").passed.sum(); print(m.assign(passes=f).sort_values("cross").round(3).to_string())
print("\nZ2"); q = d.groupby(["toy", "beta", "repeat"]).agg(sd_min=("sd_min", "first"), linear=("linear", "mean"), cross=("cross", "mean"), rest=("rest", "mean"), main=("main", "first")).reset_index(); q = q[q.groupby("toy").beta.transform("nunique") > 1]; print(q.round(4).to_string())
def field(T, Z, tr):
    U, t, R = oriented(T, Z, tr); _, line, full = decompose(T, U, tr, tr); return U, full - line
print("\nZ1")
for toy in PANEL:
    R = [r for r in runs(toy) if r[0] == main_run(toy)[0]]
    if len(R) < 2: continue
    T = truth(toy); z = [np.load(r[2]) for r in R[:2]]; tr, te = z[0]["train_ids"], z[0]["test_ids"]; (U, a), (W, b) = [field(T, x["z"].astype(float), tr) for x in z]; h = lambda S, A: np.mean([1 - ((W[te, i] - Fit(X[tr], W[tr])(X)[te, i]) ** 2).mean() / W[te, i].var() for X in [basis(S, A)] for i in range(W.shape[1])]); S = np.clip(U / 4, -1, 1); k = U.shape[1]
    print(toy, "bend-field corr", round(np.corrcoef(a[te].ravel(), b[te].ravel())[0, 1], 3), "rms", a[te].std().round(3), b[te].std().round(3), "| Z2 from Z1: R2 linear", round(h(S, terms(k, 1)), 4), "cubic", round(h(S, terms(k, 3)), 4))
