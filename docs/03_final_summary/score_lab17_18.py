"""Evaluation only: rescores the saved Lab 17 rotations (three seeds) and Lab 18-P results (three seeds, disjoint subjects) by the rough and the higher standard.
python score_lab17_18.py <lab14 worktree> <Lab 17 output folder> <Lab 18-P reports folder>"""
import sys; from pathlib import Path; import numpy as np, pandas as pd
W, A, B = map(Path, sys.argv[1:4]); H = Path(__file__).resolve().parent; sys.path.insert(0, str(W / "metric_lab/14_direct_matrix_rotation")); from directrot.eval_only.recovery import Eval, matched
O = W / "outputs/metric_lab/14_direct_matrix_rotation"; TWO = "A1 A3 A7 A1L A3L A7L".split(); rows = []; diff = 0; E = {}
for trk, first in (("B", "CI_B_E"), ("C", "CI_C"), ("D", "CI_D")):
    for seed, run in ((31, first), (73, f"CI_G_{trk}_73"), (101, f"CI_G_{trk}_101")):
        pub = pd.read_csv(A / run / "recovery.csv").set_index(["model", "frame", "config", "mode"]).MCC
        for p in sorted((A / run / "jobs").iterdir()):
            e = E.setdefault(p.name, Eval(O, p.name)); z = np.load(p / "rotations.npz")
            for k in z.files:
                fr, c, mode = k.split("|")
                if mode not in ("R", "DEP"): continue
                q = matched(e.T, e.V[fr] @ z[k].T); M = np.abs(q["C"])[:, q["perm"]]; d = np.diag(M); X = M - 2 * np.eye(len(M)); diff = max(diff, abs(q["MCC"] - pub[p.name, fr, c, mode]))
                rows.append(("Lab 17", trk != "B", p.name, seed, f"{fr}|{c}|{mode}", q["MCC"], q["MCC_min"], q["leak"], (d - np.maximum(X.max(0), X.max(1))).min()))
print("Lab 17: max |MCC - published|", diff); x = pd.read_csv(B / "POH02/per_model_confirmation.csv")
rows += [("Lab 18-P", "ZI" in r.metric, r.model, r.seed, f"{r.frame}|{r.measure}|{r.metric}|{r.stage}", r.MCC, r.MCC_min, r.leak_max, r.margin_min) for r in x.itertuples()]
D = pd.DataFrame(rows, columns="lab ica_type toy seed config MCC MCC_min leak margin".split()); D["rough"] = (D.MCC_min > .55) & (D.margin > 0); D["high"] = (D.MCC >= .8) & (D.leak <= .4) & (D.margin > 0); out = []
for (l, i, c), g in D.groupby(["lab", "ica_type", "config"]):
    r = dict(lab=l, ica_type=i, config=c, n=g.toy.nunique())
    for s in ("rough", "high"): t = g.pivot(index="toy", columns="seed", values=s); r |= {f"{s}_{k}": int(t[k].sum()) for k in t}; r[f"{s}_all"] = int(t.all(axis=1).sum()); r[f"{s}_all_24"] = int(t[~t.index.isin(TWO)].all(axis=1).sum())
    out.append(r)
R = pd.DataFrame(out).sort_values(["lab", "ica_type", "rough_all", "high_all"], ascending=[True, True, False, False]); R.to_csv(H / "lab17_18_rescored.csv", index=False); print(R.groupby(["lab", "ica_type"]).head(8).to_string(index=False))
