"""EVALUATION ONLY (W6D stage 1): origin of the decoder's curvature error.  See W6D/hypothesis.md."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_contrast import *                                                        # noqa
from sobolrot.eval_only.oracle import support_box, batched_oracle
from sobolrot import d0
from wave2.evaluate_recovery import matched
import pandas as pd
src = OUTROOT / "W6C"; out = OUTROOT / "W6D"; M = ct.registry(); MET = ["T.DX.RWGL+curv*mixed", "T.DX.RWGL+curv*self"]
for toy in sys.argv[1:] or MODELS:
    if (out / "results" / "sources" / f"{toy}.csv").is_file(): continue
    t0 = time.time(); pl = load_pl(src, toy); ev = load_ev(src, toy); tr = np.asarray(pl.splits["train"], int); te = ev["test"]; T = ev["T"]; Xraw, Xs = x_panel(pl, 31); rX, _ = ct.stepped_rows(Xs); m = len(Xs)
    lo, hi, tm, ts = support_box(toy, T[tr]); L = (T - tm) / ts; c0, s0 = frame(pl, "s9"); V = pl.z; st = ev["s9|R_star"]; sup = matched(T[te], V[te] @ st.T)
    co = np.linalg.lstsq(np.column_stack([V[tr], np.ones(len(tr))]), L[tr], rcond=None)[0]; B, b = co[:-1], co[-1]
    g = batched_oracle(toy, pl, tm, ts, T[tr[:4]], Xraw[:16]); pooled = float(np.sqrt(np.mean(V[tr].var(0)))); anc = V[anchor_ids(pl, 31, N_ANCHOR)]
    c = anc @ B + b; ok = np.all((c > lo + 1e-6) & (c < hi - 1e-6), 1); c = c[ok]; a = anc[ok]; rn = np.linalg.norm(B, axis=0)
    hs = np.minimum(.5 * pooled, .95 * np.min(np.minimum(np.where(np.isfinite(lo), c - lo, np.inf), np.where(np.isfinite(hi), hi - c, np.inf)) / rn, 1) / ct.RHO)
    ev_T = lambda TT, j: g(np.column_stack([np.repeat(TT, m, 0), np.tile(rX[j], (len(TT), 1))])).reshape(len(TT), m)
    # cubic map Z -> T (TRAIN fit), clipped into the support
    Bz = d0.Basis(V[tr], Xs, 3, 1); W3 = np.linalg.lstsq(Bz.z(V[tr]), L[tr], rcond=None)[0]; clip = lambda q: np.clip(q, lo + 1e-6, hi - 1e-6)
    r2 = lambda P: 1 - ((P - L[te]) ** 2).sum(0) / ((L[te] - L[te].mean(0)) ** 2).sum(0)
    # noise-free expectation of every trial
    sub = np.repeat(np.arange(len(pl.counts)), pl.counts); order = np.argsort(pl.starts); sub = np.repeat(order, pl.counts[order]); XS = (pl.x - pl.x_mean) / pl.x_std
    need = np.isin(sub, np.r_[tr, np.asarray(pl.splits["validation"], int)]); eta = np.zeros(len(XS)); eta[need] = g(np.column_stack([L[sub[need]], XS[need]]))
    cont = pl.cls == "C"; fs = d0.fit(pl, y=eta if cont else 1 / (1 + np.exp(-eta))); fo = d0.fit(pl); rows_ = {}
    dec = decoder_fn(pl, c0, s0); fd = lambda W, j: dec(W, rX[j])
    F = dict(ref=lambda W, j: ev_T(W @ B + b, j), dec=fd, d0star=d0.corrected(fd, rX, c0, s0, fs), d0=d0.corrected(fd, rX, c0, s0, fo), warp=lambda W, j: ev_T(clip(Bz.z(W) @ W3), j))
    E = {n: ct.ContrastEngine([ct.build(f, a, hs, Xs, pl.k, 31)[0]], haar(pl.k, 64, 31, 61)) for n, f in F.items()}; blk = {n: e._one(e.g[0], st) for n, e in E.items()}; rec = []
    L1 = lambda x, y, q: float(np.abs(ct.nz(blk[x][q]) - ct.nz(blk[y][q])).sum() / 2)
    for n in F:
        r = dict(toy=toy, source=n, anchors=len(a), DD_L1=L1(n, "ref", "DD"), DD_ratio=float(blk[n]["DD"].sum() / blk["ref"]["DD"].sum()), DX_L1=L1(n, "ref", "DX"), DD_vs_d0star=L1(n, "d0star", "DD"), DD_tot_vs_d0star=float(blk[n]["DD"].sum() / blk["d0star"]["DD"].sum()), curv=E[n].curv)
        r.update(R2_lin=float(r2(V[te] @ B + b).min()), R2_cub=float(r2(Bz.z(V[te]) @ W3).min()))
        if n in ("d0star", "d0"): f = fs if n == "d0star" else fo; r.update(lam=min(f["path"], key=lambda z: z["val"])["lam"], val_dec=f["path"][0]["val"], val_best=min(z["val"] for z in f["path"]))
        if n in ("d0star", "warp"):
            for mid in MET:
                z = solve(lambda R: M[mid](E[n].F(np.asarray(R))), pl.k, 31, "P"); q = matched(T[te], V[te] @ np.asarray(z["R"]).T)
                r["MCC|" + mid] = q["MCC"]; r["leak|" + mid] = q["leak_max"]; r["ok|" + mid] = bool(sup["MCC"] - q["MCC"] <= .05 and q["leak_max"] < threshold(toy))
        rec.append(r)
    d = pd.DataFrame(rec); atomic_csv(out / "results" / "sources" / f"{toy}.csv", d); print(toy, f"{time.time()-t0:.0f}s", d[["source", "DD_L1", "DD_ratio", "DX_L1", "DD_vs_d0star"]].round(2).to_dict("split")["data"], flush=True)
