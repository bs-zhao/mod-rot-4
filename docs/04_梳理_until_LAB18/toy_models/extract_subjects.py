"""Numbers extracted from the large local files (datasets of 120-250 MB per model, network outputs): one row per subject for all 8000 subjects.
Run from the repository root:  python "docs/04_梳理_until_LAB18/toy_models/extract_subjects.py" <lab14 worktree>
subjects/<MODEL>.csv.gz   true T, trial summaries, network Z, supervised U and blind U of every subject
trial_response_bins.csv.gz   all trials of a model condensed to 20 equal-count bins per stimulus dimension and of eta"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; W = Path(sys.argv[1]); M = "FC[UX.RWGL|UU.GL.S0.03]"
net = pd.read_csv(HERE / "networks_beta_r2.csv").set_index("model")
r5 = lambda a: np.char.mod("%.5g", a)


def full(m):  # final method run on all TRAIN subjects (Lab 14 wave DM-G3, search seed 31)
    with np.load(W / f"outputs/metric_lab/14_direct_matrix_rotation/DMG03/blind/{m}/s9_2__trial__glm3__i31_s31.npz") as z: return z["R"][list(z["ids"]).index(M), 0]


def one(m):
    d = ROOT / f"outputs/models/generate/{m}"; man = json.loads((d / "s1_generate__manifest.json").read_text(encoding="utf-8")); L = m.endswith("L")
    with np.load(d / "s1_generate__dataset.npz") as f: T, n, sid, x, h, y = (f[k] for k in ("parameters", "trial_counts", "subject_index", "x", "logit", "y" if L else "choice"))
    y, h, x = y.astype(float), h.astype(float), x.astype(float); N = len(T); mean = lambda v: np.bincount(sid, v, N) / n
    c = {"subject": np.arange(N), "split": np.full(N, "", dtype=object), "trials": n}
    out = {f"T_{k}": T[:, i] for i, k in enumerate(man["parameters"])}
    my, mh = mean(y), mean(h); out |= {"Y_mean": my, "eta_mean": mh, "eta_sd": np.sqrt(np.maximum(mean(h * h) - mh ** 2, 0))}
    if L: out |= {"Y_sd": np.sqrt(mean(y * y) - my ** 2)}
    else: p = 1 / (1 + np.exp(-h)); out |= {"loglik_true_per_trial": mean(np.where(y > 0, np.log(np.maximum(p, 1e-300)), np.log(np.maximum(1 - p, 1e-300))))}
    R = ROOT / net.run_folder[m]
    with np.load(R / "s5_extract_z/latent.npz") as f:
        Z = f["z"].astype(float); lv = f["z_logvar"]
        for s in ("train", "validation", "test"): c["split"][f[s + "_ids"]] = s
    k = Z.shape[1]; out |= {f"Z{i+1}": Z[:, i] for i in range(k)} | {f"Z{i+1}_posterior_sd": np.exp(lv[:, i] / 2) for i in range(k)}
    with np.load(R / "s8_2_supervised_rotation/rotated_z.npz") as f: S = f["rz"]
    out |= {f"Usup_{q}": S[:, i] for i, q in enumerate(man["parameters"])}
    b = np.load(ROOT / "docs/03_final_summary/final_rotations.npz")
    U = ((Z - b[m + "|center"]) / b[m + "|scale"]) @ full(m).T
    te = c["split"] == "test"; C = np.corrcoef(U[te].T, T[te].T)[:k, k:]
    from scipy.optimize import linear_sum_assignment as lsa
    i, j = lsa(-np.abs(C)); V = np.empty_like(U); V[:, j] = U[:, i] * np.sign(C[i, j])
    out |= {f"Ublind_{q}": V[:, a] for a, q in enumerate(man["parameters"])}
    G = np.corrcoef(V[te].T, T[te].T)[:k, k:]
    D = pd.DataFrame(c | {a: r5(v) for a, v in out.items()}); (HERE / "subjects").mkdir(exist_ok=True)
    D.to_csv(HERE / f"subjects/{m}.csv.gz", index=False, compression=dict(method="gzip", mtime=0, compresslevel=9))
    rows = []
    for a, v in [("eta", h)] + [(f"x{i+1}", x[:, i]) for i in range(x.shape[1])]:
        e = np.unique(np.quantile(v[::7], np.linspace(0, 1, 21)[1:-1])); g = np.searchsorted(e, v, side="right"); q = np.bincount(g, minlength=len(e) + 1)
        mm = lambda w: np.bincount(g, w, len(e) + 1) / np.maximum(q, 1); a1, a2, a3 = mm(v), mm(h), mm(y); s2 = np.sqrt(np.maximum(mm(h * h) - a2 ** 2, 0))
        rows += [dict(model=m, variable=a, bin=t + 1, trials=int(q[t]), variable_mean=a1[t], eta_mean=a2[t], eta_sd=s2[t], Y_mean=a3[t]) for t in range(len(q)) if q[t]]
    return m, float(np.diag(G).mean()), rows


if __name__ == "__main__":
    ms = sys.argv[2:] or list(net.index); r = pd.read_csv(ROOT / "metric_lab/14_direct_matrix_rotation/results/DMG03_blind_recovery.csv.gz"); r = r[(r.metric == M) & (r.frame == "s9_2") & (r.spec == "trial|glm3")].set_index("toy").MCC
    with ProcessPoolExecutor(5) as ex: res = list(ex.map(one, ms))
    print("MCC of extracted blind U equals the published one, max difference:", max(abs(v - r[m]) for m, v, _ in res))
    if len(ms) == 30: pd.DataFrame([q for *_, w in res for q in w]).to_csv(HERE / "trial_response_bins.csv.gz", index=False, float_format="%.6g", compression=dict(method="gzip", mtime=0))
