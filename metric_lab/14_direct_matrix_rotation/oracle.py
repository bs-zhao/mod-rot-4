"""EVALUATION ONLY.  O-noisy: the same response features and search, but the latent is the true T (standardised, then hidden by a random rotation).
A metric that fails here prefers wrong axes even without any encoder distortion.  Never read by a blind run."""
import argparse, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from directrot.io import *; from directrot import search, moments, metrics, tensor; from directrot.eval_only.recovery import matched, THR
import run as RUN, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--specs", nargs="+", default=["ols|mom", "eb|pol3", "eb|loc4"]); ap.add_argument("--out", default="oracle_noisy"); ap.add_argument("--model", nargs="+", default=[t for t in PANEL if not t.startswith("C3")]); a = ap.parse_args(); out = paths()[1]; rec = []
for t in a.model:
    e = load_npz(out / f"frozen_inputs/eval_only/{t}.npz"); bl = Blind(out / f"frozen_inputs/blind/{t}.npz"); T = e["T"]; xb, F = RUN.features_for(out, t, bl, 31); te = np.sort(e["test"]); k = bl.k; Q = search.haar(k, 1, 999)[0]; T0 = (T - T[bl.train].mean(0)) / T[bl.train].std(0); V = T0 @ Q.T
    for s in a.specs:
        f, kind = s.split("|"); S, info = moments.state(kind, V[bl.train], F[f][:, np.isin(bl.ids, bl.train)], xb, 31); B = RUN.bound(S, k); r = search.run(B, k, 31, "P"); Ls = B.F(Q.T[None]); 
        for i, m in enumerate(r["ids"]): q = matched(T[te], V[te] @ r["R"][i, 0].T); ls = float(B.eval(m, Ls)[0]); rec.append(dict(toy=t, spec=s, metric=m, MCC=q["MCC"], leak_max=q["leak"], passed=bool(q["MCC"] >= .95 and q["leak"] < THR(t)), dL=(float(r["f"][i, 0]) - ls) / max(float(r["spread"][i]), 1e-12)))
    print(t, flush=True); save_csv(out / "diagnostics" / f"{a.out}.csv", pd.DataFrame(rec))
d = pd.DataFrame(rec); c = d.groupby(["spec", "metric"]).agg(passed=("passed", "sum"), n=("toy", "nunique"), med=("MCC", "median")).sort_values(["passed", "med"], ascending=False); print(c.head(25).to_string()); print(d.groupby(["spec", "toy"]).passed.mean().unstack(0).round(3).to_string())
