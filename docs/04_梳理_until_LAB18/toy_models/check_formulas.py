"""Recompute eta for all 30 toys from the formulas printed in README.md (written here
independently of models/src) and compare with the saved logit; also collect dataset statistics.
Run from the repository root:  python "docs/04_梳理_until_LAB18/toy_models/check_formulas.py"
Needs the local datasets outputs/models/generate/<MODEL>/ (not in git)."""
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = "C1 C2 C3 CR3 CR4 CR5 A1 A2 A3 A6 A7 A8 A9 A10 A11".split()
MODELS = BASE + [m + "L" for m in BASE]
s3, s5 = np.sqrt(3), np.sqrt(5)


def w(p, g):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return 1 / (1 + np.exp(-g * np.log(p / (1 - p))))


def cpt(x, alpha, lam, gam, tau, scale):
    def V(g, l, p):
        return w(p, gam) * (g * scale) ** alpha - lam * w(1 - p, gam) * (l * scale) ** alpha
    return tau * (V(*x[:, :3].T) - V(*x[:, 3:].T))


def eta(model, x, t):
    base, L = model.rstrip("L"), model.endswith("L")
    c = [t[:, i] for i in range(t.shape[1])]
    X = [x[:, i] for i in range(x.shape[1])]
    z = [2 * v - 1 for v in X]
    if base == "C1":
        return c[0] + s3 * (c[1] * X[0] + c[2] * X[1] + c[3] * X[2])
    if base in ("C2", "C3"):
        a, b, d, e = X
        q = lambda u, v: (3 * u**2 - 1) - (3 * v**2 - 1)
        r = c[0] + s3 * c[1] * (a - b) + s5 / 2 * c[2] * q(a, b) + s3 * c[3] * (d - e)
        return r if base == "C2" else r + s5 / 2 * c[4] * q(d, e) + 3 * c[5] * (a * d - b * e)
    if base == "CR3":
        return cpt(x, c[0], c[1], c[2], c[3], .01)
    if base in ("CR4", "CR5"):
        return cpt(x, 1.0, c[0], c[1], c[2], .01)
    if base == "A1":
        e = c[0] * X[0] ** c[1]; return e if L else 8 * (e - .3)
    if base == "A2":
        e = c[0] * X[0] + c[1] * X[1] + c[2]; return e if L else 3 * (e - 1)
    if base == "A3":
        e = c[0] * X[0] + c[0] * c[1] * X[1]; return e if L else 12 * (e - .2)
    if base == "A6":
        e = c[0] * z[0] + c[1] * z[1] + c[2] * z[0] * z[1] + c[3]; return e if L else 3 * (e - .5)
    if base == "A7":
        e = c[0] * np.exp(c[1] * z[0]); return e if L else 6 * (e - .5)
    if base == "A8":
        e = c[0] * X[0] ** c[1] + 3 * c[2] * c[3] * X[1] ** c[1] + c[2] * z[2]
        return e if L else 4 * (e - 1)
    if base == "A9":
        return (c[0] + s3 * c[1] * (z[0] - z[1]) + 1.5 * s5 * c[2] * (z[0]**2 - z[1]**2)
                + s3 * c[3] * (z[2] - z[3]))
    if base == "A10":
        return c[0] * X[0] ** c[1] + c[0] * c[2] * X[1] ** c[1] + c[3]
    if base == "A11":
        return cpt(x, .02 + 1.98 * c[0], .3 + 1.7 * c[1], .02 + 2.98 * c[2], 1 + 5 * c[3], 2.0)


def one(m):
    d = ROOT / "outputs/models/generate" / m
    man = json.loads((d / "s1_generate__manifest.json").read_text(encoding="utf-8"))
    f = np.load(d / "s1_generate__dataset.npz", allow_pickle=False)
    T, n, sid, x, h = (f[k] for k in ("parameters", "trial_counts", "subject_index", "x", "logit"))
    pick = np.random.default_rng(0).choice(len(h), 200_000, replace=False)
    e = eta(m, x[pick].astype(float), T[sid[pick]].astype(float))
    err = np.abs(e - h[pick]).max()
    h = h.astype(float)
    r = dict(model=m, subjects=len(T), trials=len(h), trials_min=int(n.min()), trials_max=int(n.max()),
             dim_T=T.shape[1], dim_X=x.shape[1], eta_max_abs_error=f"{err:.1e}", eta_mean=round(h.mean(), 4),
             eta_var=round(h.var(), 4), eta_min=round(h.min(), 3), eta_max=round(h.max(), 3))
    if m.endswith("L"):
        y = f["y"].astype(float); res = y - h
        r |= dict(noise_sd=round(man["noise_sd"], 4), noise_seed=man["noise_seed"],
                  realised_R2=round(1 - res.var() / y.var(), 4))
    else:
        p = 1 / (1 + np.exp(-h))
        r |= dict(choice_rate=round(float(f["choice"].mean()), 4),
                  best_possible_accuracy=round(float(np.maximum(p, 1 - p).mean()), 4))
    r |= dict(data_seed=man.get("data_seed"), design_seed=man.get("design_seed"))
    par = [dict(model=m, kind="T", name=k, min=T[:, i].min(), q05=np.quantile(T[:, i], .05), mean=T[:, i].mean(),
                q95=np.quantile(T[:, i], .95), max=T[:, i].max(), sd=T[:, i].std())
           for i, k in enumerate(man["parameters"])]
    par += [dict(model=m, kind="X", name=f"x{i+1}", min=x[:, i].min(), q05=np.quantile(x[::20, i], .05),
                 mean=x[:, i].mean(), q95=np.quantile(x[::20, i], .95), max=x[:, i].max(), sd=x[:, i].std())
            for i in range(x.shape[1])]
    c = np.corrcoef(T.T); np.fill_diagonal(c, 0)
    r["T_max_abs_corr"] = round(float(np.abs(c).max()), 4)
    return r, par, man


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        out = list(ex.map(one, sys.argv[1:] or MODELS))
    keys = list(dict.fromkeys(k for r, _, _ in out for k in r))
    with open(HERE / "dataset_statistics.csv", "w", newline="", encoding="utf-8") as g:
        c = csv.DictWriter(g, keys); c.writeheader(); c.writerows(r for r, _, _ in out)
    with open(HERE / "parameter_and_stimulus_ranges.csv", "w", newline="", encoding="utf-8") as g:
        rows = [{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in q.items()}
                for _, p, _ in out for q in p]
        c = csv.DictWriter(g, list(rows[0])); c.writeheader(); c.writerows(rows)
    for r, _, man in out:
        print(r)
    print(json.dumps(out[6][2]))
