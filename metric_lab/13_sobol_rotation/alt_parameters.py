"""EVALUATION ONLY, post hoc (W6D stage 1b).  Do the failed W6C axes match another natural parametrisation of the same model?
The composites were chosen by the analyst from each model's formula, AFTER seeing the failures.  Control: the best |corr| that 2000 Haar-random
rotations reach for the same composite (max over axes), so picking the best of k axes is accounted for."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_contrast import *                                                        # noqa
import pandas as pd
src = OUTROOT / "W6C"; out = OUTROOT / "W6D"; MID = "T.DX.RWGL+curv*mixed"
COMP = {"A1": {"a/(1+b)": lambda t: t[:, 0] / (1 + t[:, 1])}, "A3": {"a*b": lambda t: t[:, 0] * t[:, 1]}, "A7": {"a*b": lambda t: t[:, 0] * t[:, 1]},
        "A8": {"c*d": lambda t: t[:, 2] * t[:, 3]}, "A10": {"a*b": lambda t: t[:, 0] * t[:, 1], "a*c": lambda t: t[:, 0] * t[:, 2]}}
cor = lambda U, q: np.abs(np.corrcoef(U.T, q)[-1, :-1]); rec = []
for toy in [m + s for m in COMP for s in ("", "L")]:
    pl = load_pl(src, toy); ev = load_ev(src, toy); te = ev["test"]; T = ev["T"][te]; Z = pl.z[te]; X1 = np.column_stack([Z, np.ones(len(Z))]); S = Z @ ev["s9|R_star"].T
    HR = haar(pl.k, 2000, 5, 99); r2 = lambda y: 1 - np.var(y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]) / np.var(y); U = {}
    for s in (31, 73, 101):
        with np.load(src / "blind" / toy / f"i{s}_s{s}.npz") as z:
            d = [r for r in json.loads(str(z["rows"])) if (r["metric"], r["measure"], r["variant"]) == (MID, "h05", "s9")][0]; U[s] = Z @ z[d["tag"]].T
    for nm, f in COMP[toy.removesuffix("L")].items():
        q = f(T); rnd = np.array([cor(Z @ R.T, q).max() for R in HR]); r = dict(toy=toy, composite=nm, R2_from_Z=r2(q), worst_true_R2_from_Z=min(r2(t) for t in T.T), Rstar=cor(S, q).max())
        r.update({f"blind{s}": cor(u, q).max() for s, u in U.items()}); r.update(haar_median=float(np.median(rnd)), haar_p95=float(np.quantile(rnd, .95)), p=float(np.mean(rnd >= np.median([r[f"blind{s}"] for s in U])))); rec.append(r)
d = pd.DataFrame(rec); atomic_csv(out / "results" / "alt_parameters.csv", d); print(d.round(3).to_string(index=False))
