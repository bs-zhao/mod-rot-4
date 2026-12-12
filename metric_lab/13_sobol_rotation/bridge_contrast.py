"""EVALUATION ONLY (README W6-05).  W6C objectives searched on the TRUE function composed with the TRAIN affine map T_std ~ V B + b
(frame s9), same anchors/X/seed as the decoder arm; box shrunk per anchor to stay inside the true support.  Also the variant in which B is
replaced by its nearest orthogonal matrix times the mean singular value (geometry made ideal).  Separates affine mismatch / decoder response error."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_contrast import *                                                        # noqa
from sobolrot.eval_only.oracle import support_box, batched_oracle
from wave2.evaluate_recovery import matched
import pandas as pd
out = OUTROOT / "W6C"; METRICS = ["T.DX.RWGL+curv*mixed", "T.DX.RWGL+curv*self", "T.DX+DD.SL0m"]; HT = .5; M = ct.registry(); rec = []
for toy in sys.argv[1:] or MODELS:
    pl = load_pl(out, toy); ev = load_ev(out, toy); tr = np.asarray(pl.splits["train"], int); te = ev["test"]; T = ev["T"]; Xraw, Xs = x_panel(pl, 31); rX, _ = ct.stepped_rows(Xs); m = len(Xs)
    lo, hi, tm, ts = support_box(toy, T[tr]); c0, s0 = frame(pl, "s9"); V = (pl.z - c0) / s0; st = ev["s9|R_star"]; sup = matched(T[te], V[te] @ st.T)
    co = np.linalg.lstsq(np.column_stack([V[tr], np.ones(len(tr))]), (T[tr] - tm) / ts, rcond=None)[0]; B, b = co[:-1], co[-1]
    U_, sv, Wt = np.linalg.svd(B); g = batched_oracle(toy, pl, tm, ts, T[tr[:4]], Xraw[:16]); pooled = float(np.sqrt(np.mean(V[tr].var(0)))); anc = V[anchor_ids(pl, 31, N_ANCHOR)]
    for kind, BB in (("affine", B), ("orthogonalised", U_ @ Wt * sv.mean())):
        c = anc @ BB + b; inside = np.all((c > lo + 1e-6) & (c < hi - 1e-6), 1); c = c[inside]; a = anc[inside]; rn = np.linalg.norm(BB, axis=0)
        hs = np.minimum(HT * pooled, .95 * np.min(np.minimum(np.where(np.isfinite(lo), c - lo, np.inf), np.where(np.isfinite(hi), hi - c, np.inf)) / rn, 1) / ct.RHO)
        f = lambda W, j: g(np.column_stack([np.repeat(W @ BB + b, m, 0), np.tile(rX[j], (len(W), 1))])).reshape(len(W), m)
        K, err = ct.build(f, a, hs, Xs, pl.k, 31); e = ct.ContrastEngine([K], haar(pl.k, 64, 31, 61))
        for mid in METRICS:
            z = solve(lambda R: M[mid](e.F(np.asarray(R))), pl.k, 31, "P"); q = matched(T[te], V[te] @ np.asarray(z["R"]).T)
            rec.append(dict(toy=toy, kind=kind, metric=mid, MCC=q["MCC"], leak=q["leak_max"], sup=sup["MCC"], passed=bool(sup["MCC"] - q["MCC"] <= .05 and q["leak_max"] < threshold(toy)),
                            cond=sv[0] / sv[-1], anchors=len(a), h_med=float(np.median(hs)), err=err))
    atomic_csv(out / "results" / "bridge" / f"{toy}.csv", pd.DataFrame([r for r in rec if r["toy"] == toy])); print("bridge", toy, flush=True)
