"""Evaluation only (uses TEST T).  Rescores the saved, frozen Lab 14 blind rotations (7 subject resamplings) by the practical standard pre-registered in Lab 18-P:
MCC >= .80, largest non-matched |r| <= .40, every matched |r| larger than all others in its row and column; and by the rough standard (final): every matched |r| > .55 and larger than all others in its row and column.   python score_practical.py <lab14 worktree>"""
import sys; from pathlib import Path; import numpy as np, pandas as pd
W = Path(sys.argv[1]); H = Path(__file__).resolve().parent; sys.path.insert(0, str(W / "metric_lab/14_direct_matrix_rotation")); from directrot.eval_only.recovery import Eval, matched; from directrot.search import haar
O = W / "outputs/metric_lab/14_direct_matrix_rotation"; RUNS = ["keep0", "keep1"] + [f"drop{i}" for i in range(5)]
PANEL = "C1 C2 C3 CR3 CR4 CR5 A1 A2 A3 A6 A7 A8 A9 A10 A11".split(); PANEL += [t + "L" for t in PANEL]
def full(T, U):
    q = matched(T, U); A = np.abs(q["C"])[:, q["perm"]]; d = np.diag(A); B = A - 2 * np.eye(len(A)); m = (d - np.maximum(B.max(0), B.max(1))).min(); return dict(MCC=q["MCC"], MCC_min=q["MCC_min"], leak=q["leak"], margin=m, practical=bool(q["MCC"] >= .8 and q["leak"] <= .4 and m > 0), rough=bool(q["MCC_min"] > .55 and m > 0))
rows, base = [], []
for t in PANEL:
    e = Eval(O, t); V = e.V["s9_2"]; sup = full(e.T, V @ e.Rstar["s9_2"].T); rnd = [full(e.T, V @ R.T) for R in haar(V.shape[1], 4096, 7)]; base.append(dict(toy=t, random=np.mean([x["practical"] for x in rnd]), random_rough=np.mean([x["rough"] for x in rnd]), **{"sup_" + k: v for k, v in sup.items()}))
    for r in RUNS:
        f, = (O / f"DMR01_{r}/blind" / t).glob("*.npz"); z = np.load(f)
        for i, m in enumerate(z["ids"]): q = full(e.T, V @ z["R"][i, 0].T); rows.append(dict(toy=t, run=r, metric=str(m), **q, strict=e.score("s9_2", z["R"][i, 0])[0]["passed"]))
d, b = pd.DataFrame(rows), pd.DataFrame(base); d.to_csv(H / "practical_all_runs.csv", index=False, float_format="%.4f"); b.to_csv(H / "baseline.csv", index=False, float_format="%.4f")
for c in ("rough", "practical", "strict"): x = d.pivot_table(index="metric", columns="run", values=c, aggfunc="sum")[RUNS]; x["all7"] = d.groupby(["metric", "toy"])[c].min().groupby("metric").sum(); print(c); print(x.to_string())
print("random expected", round(b.random.sum(), 2), "rough", round(b.random_rough.sum(), 2), "supervised", int(b.sup_practical.sum()), int(b.sup_rough.sum())); g = d.groupby(["metric", "toy"], sort=False).agg(MCC=("MCC", "median"), MCCw=("MCC", "min"), leak=("leak", "median"), leakw=("leak", "max"), margin=("margin", "min"), n=("practical", "sum"), s=("strict", "sum")).reset_index()
for m in d.metric.unique()[1:2]: print(m); print(g[g.metric == m].drop(columns="metric").merge(b[["toy", "random", "sup_MCC", "sup_leak", "sup_practical"]]).round(3).to_string())
print(g.pivot(index="toy", columns="metric", values="n").reindex(PANEL).to_string())
