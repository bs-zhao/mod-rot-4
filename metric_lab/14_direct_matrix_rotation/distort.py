"""EVALUATION ONLY diagnostic: replace T step by step by Z and see where the metrics break.
T -> axis (E[U_i|T_i], coordinate-wise bend) -> smooth (E[U|T], all bends, no noise) -> axisn (axis + real residual noise) -> Z (=U)"""
import argparse, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from directrot.io import *; from directrot import search, moments, metrics, tensor; from directrot.eval_only.recovery import matched, THR, Eval
import run as RUN, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--specs", nargs="+", default=["eb|pol3"]); ap.add_argument("--model", nargs="+", default=[t for t in PANEL if not t.startswith("C3")]); ap.add_argument("--tag", default="distort"); a = ap.parse_args(); out = paths()[1]; rec = []
MET = [f"{q}[{x}|{u}]" for x in ("UX.RWGL", "UX.GL.S0.03", "UMX.RWGL", "UX.COL0.S0.03") for u in ("UU.MIX.S0.01", "UU.GL.S0.03", "UU.SELF.S0.01", "UUm.SELF.S0.01") for q in ("FC", "F0.25", "F0.5", "F0.75")] + ["UX.RWGL", "UX.GL.HOY", "UX.GL.S0.03", "UX.PROF", "UX.ROWSP", "UMX.RWGL", "UU.GL.S0.03", "UU.MIX.S0.01", "UU.mixshare", "UU.selfshare", "JD.UX.eq", "JD.UX.all", "UX.COL1.HOY", "SL0.UXUU.e0.03", "UUU.two", "UUU.nonmultilin"]
for t in a.model:
    ev = Eval(out, t); bl = Blind(out / f"frozen_inputs/blind/{t}.npz"); e = load_npz(out / f"frozen_inputs/eval_only/{t}.npz"); T = e["T"]; xb, F = RUN.features_for(out, t, bl, 31); te = np.sort(e["test"]); k = bl.k; tr = bl.train; T0 = (T - T[tr].mean(0)) / T[tr].std(0); U = (bl.Z - bl.Z.mean(0)) @ ev.Rstar["s9"].T
    C = np.corrcoef(T0[tr].T, U[tr].T)[:k, k:]; p = search.linear_sum_assignment(-np.abs(C))[1]; U = U[:, p] * np.sign(C[np.arange(k), p]); U = U / np.sqrt(U[tr].var(0).mean())
    ax = np.stack([np.polynomial.Polynomial.fit(T0[tr, i], U[tr, i], 7)(T0[:, i]) for i in range(k)], 1); deg = {2: 8, 3: 6, 4: 5, 6: 3}[k]; P, _ = moments.mono(T0 / 2, deg); cf = np.linalg.lstsq(P[tr], U[tr], rcond=None)[0]; sm = P @ cf; res = U - sm
    r2a, r2s = 1 - ((U - ax) ** 2).mean(0) / U.var(0), 1 - res.var(0) / U.var(0); print(t, "R2 axis", r2a.round(3), "R2 smooth", r2s.round(3), flush=True)
    for n, V in dict(T=T0, axis=ax, smooth=sm, axisn=ax + res, Z=U).items():
        Q = search.haar(k, 1, 999)[0]; V = (V - V[tr].mean(0)) @ Q.T
        for s in a.specs:
            f, kind = s.split("|"); S, info = moments.state(kind, V[tr], F[f][:, np.isin(bl.ids, tr)], xb, 31); B = RUN.bound(S, k); r = search.run(B, k, 31, "P", MET); Ls = B.F(Q.T[None])
            for i, m in enumerate(MET): q, s0 = matched(T[te], V[te] @ r["R"][i, 0].T), matched(T[te], V[te] @ Q); ls = float(B.eval(m, Ls)[0]); rec.append(dict(toy=t, latent=n, spec=s, metric=m, MCC=q["MCC"], leak_max=q["leak"], sup=s0["MCC"], passed=bool(q["MCC"] >= s0["MCC"] - .05 and q["leak"] < THR(t)), dL=(float(r["f"][i, 0]) - ls) / max(float(r["spread"][i]), 1e-12)))
    save_csv(out / "diagnostics" / f"{a.tag}.csv", pd.DataFrame(rec))
d = pd.DataFrame(rec); L = ["T", "axis", "axisn", "smooth", "Z"]; print(d.groupby(["metric", "latent"]).passed.sum().unstack()[L].sort_values("smooth", ascending=False).to_string()); print(d.groupby(["toy", "latent"]).passed.mean().unstack()[L].round(2).to_string())
