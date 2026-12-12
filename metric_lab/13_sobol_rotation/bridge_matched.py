"""EVALUATION ONLY.  Fair control for bridge_contrast.py: the DECODER searched on exactly the bridge's anchors (those mapped inside the true
support) and per-anchor shrunken boxes; plus decoder-vs-bridged-truth response error and the energy blocks of both at R*."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_contrast import *                                                        # noqa
from sobolrot.eval_only.oracle import support_box, batched_oracle
from wave2.evaluate_recovery import matched
import pandas as pd
out = OUTROOT / "W6C"; M = ct.registry(); MET = ["T.DX.RWGL+curv*mixed", "T.DX.RWGL+curv*self", "T.DX+DD.SL0m"]
for toy in sys.argv[1:] or MODELS:
    pl = load_pl(out, toy); ev = load_ev(out, toy); tr = np.asarray(pl.splits["train"], int); te = ev["test"]; T = ev["T"]; Xraw, Xs = x_panel(pl, 31); rX, _ = ct.stepped_rows(Xs); m = len(Xs)
    lo, hi, tm, ts = support_box(toy, T[tr]); c0, s0 = frame(pl, "s9"); V = (pl.z - c0) / s0; st = ev["s9|R_star"]; sup = matched(T[te], V[te] @ st.T)
    co = np.linalg.lstsq(np.column_stack([V[tr], np.ones(len(tr))]), (T[tr] - tm) / ts, rcond=None)[0]; B, b = co[:-1], co[-1]
    g = batched_oracle(toy, pl, tm, ts, T[tr[:4]], Xraw[:16]); pooled = float(np.sqrt(np.mean(V[tr].var(0)))); anc = V[anchor_ids(pl, 31, N_ANCHOR)]
    c = anc @ B + b; ok = np.all((c > lo + 1e-6) & (c < hi - 1e-6), 1); c = c[ok]; a = anc[ok]; rn = np.linalg.norm(B, axis=0)
    hs = np.minimum(.5 * pooled, .95 * np.min(np.minimum(np.where(np.isfinite(lo), c - lo, np.inf), np.where(np.isfinite(hi), hi - c, np.inf)) / rn, 1) / ct.RHO)
    dec = decoder_fn(pl, c0, s0); fd = lambda W, j: dec(W, rX[j]); ft = lambda W, j: g(np.column_stack([np.repeat(W @ B + b, m, 0), np.tile(rX[j], (len(W), 1))])).reshape(len(W), m)
    Ed, Et = (ct.ContrastEngine([ct.build(f, a, hs, Xs, pl.k, 31)[0]], haar(pl.k, 64, 31, 61)) for f in (fd, ft)); yd, yt = fd(a, 0), ft(a, 0)
    Fd, Ft = Ed._one(Ed.g[0], st), Et._one(Et.g[0], st); r = dict(toy=toy, anchors=len(a), h_med=float(np.median(hs)), eta_R2=float(1 - ((yd - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()))
    for q in ("DX", "DD"): r[q + "_L1"] = float(np.abs(ct.nz(Fd[q]) - ct.nz(Ft[q])).sum() / 2); r[q + "_ratio"] = float(Fd[q].sum() / Ft[q].sum())
    for mid in MET:
        z = solve(lambda R: M[mid](Ed.F(np.asarray(R))), pl.k, 31, "P"); q = matched(T[te], V[te] @ np.asarray(z["R"]).T)
        r["ok|" + mid] = bool(sup["MCC"] - q["MCC"] <= .05 and q["leak_max"] < threshold(toy))
    atomic_csv(out / "results" / "bridge_matched" / f"{toy}.csv", pd.DataFrame([r])); print("matched", toy, flush=True)
