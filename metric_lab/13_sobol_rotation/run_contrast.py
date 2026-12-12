"""Batch C runner: finite-contrast engine, full numerical search for EVERY metric x scale x frame x model (no truth-labelled screen).
stages: blind (caches + search, truth firewall) | oracle (true function, EVALUATION ONLY) | lock | evaluate"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import *                                                                     # noqa
from sobolrot import contrast as ct
SCALES = dict(h05=(0.5,), h10=(1.0,), h15=(1.5,), avg=(0.5, 1.0, 1.5)); N_ANCHOR = 32
CONFIG.update(n_x_random=64, n_x_bank=128); CORRECT = None                             # "d0": decoder corrected by observed TRAIN data (W6D)


def d0_fit(out, toy, pl):
    from sobolrot import d0
    f = out / "d0" / f"{toy}.npz"
    if not f.is_file():
        r = d0.fit(pl); write_npz(f, theta=r["theta"], ridge_path=np.array(json.dumps([dict(lam=str(q["lam"]), val=q["val"]) for q in r["path"]])))
    Xs = (pl.x - pl.x_mean) / pl.x_std; rng = np.random.default_rng(13)                    # same basis draw as d0.fit
    with np.load(f) as a: return dict(theta=a["theta"], basis=d0.Basis(pl.z[np.asarray(pl.splits["train"], int)], Xs[rng.choice(len(Xs), 100000)], 3, 2))


def gram(out, toy, arm, variant, h, seed):
    f = out / "cache" / arm / f"h{h}" / toy / f"{variant}_i{seed}.npz"
    if f.is_file():
        with np.load(f) as a: return {x: a[x] for x in ("A", "K0", "KC", "KX", "KR")}
    pl = load_pl(out, toy); tr = np.asarray(pl.splits["train"], int); Xraw, Xs = x_panel(pl, seed); rowsX, _ = ct.stepped_rows(Xs); m = len(Xs)
    ids = anchor_ids(pl, seed, N_ANCHOR); t0 = time.time()
    if arm == "I":
        import torch
        from wave4_2.surfaces import DecoderSurface
        s = DecoderSurface(pl); dev = "cuda" if torch.cuda.is_available() else "cpu"; net = s.net.to(dev); c0, s0 = frame(pl, variant)
        V = (pl.z - c0) / s0; pooled = float(np.sqrt(np.mean(V[tr].var(0)))); anchors = V[ids]; hs = np.full(len(ids), h * pooled)
        XT = [torch.as_tensor(r, dtype=torch.float64, device=dev) for r in rowsX]
        def evalf(W, j):
            Z = torch.as_tensor(c0 + s0 * W, dtype=torch.float64, device=dev); n = len(Z)
            with torch.no_grad(): o = net(torch.cat((XT[j].repeat(n, 1), Z.repeat_interleave(m, 0)), 1))
            y = o[:, 0] * s.ys + s.ym if s.continuous else o[:, 1] - o[:, 0]
            return y.reshape(n, m).cpu().numpy()
        if CORRECT == "d0":
            from sobolrot import d0
            evalf = d0.corrected(evalf, rowsX, c0, s0, d0_fit(out, toy, pl))
    else:
        from sobolrot.eval_only.oracle import support_box, batched_oracle
        T = load_ev(out, toy)["T"]; lo, hi, tm, ts = support_box(toy, T[tr]); anchors = ((T - tm) / ts)[ids]
        d = np.min(np.minimum(np.where(np.isfinite(lo), anchors - lo, np.inf), np.where(np.isfinite(hi), hi - anchors, np.inf)), 1)
        hs = np.minimum(h, .95 * d / ct.RHO); g = batched_oracle(toy, pl, tm, ts, T[tr[:4]], Xraw[:16])
        def evalf(W, j):
            n = len(W); return g(np.column_stack([np.repeat(W, m, 0), np.tile(rowsX[j], (n, 1))])).reshape(n, m)
    K, err = ct.build(evalf, anchors, hs, Xs, pl.k, seed)
    if not all(np.isfinite(v).all() for v in K.values()): raise FloatingPointError(toy)
    write_npz(f, **K, meta=np.array(json.dumps(dict(val_rel_err=err, h=[float(hs.min()), float(np.median(hs))], code=code_digest(), seconds=time.time() - t0))))
    print(f"cached {toy} {arm} {variant} h{h} err={err:.2e} {time.time()-t0:.1f}s", flush=True); return K


def engine(out, toy, arm, variant, scale, seed):
    gs = [gram(out, toy, arm, variant, h, seed) for h in SCALES[scale]]
    return ct.ContrastEngine(gs, haar(gs[0]["A"].shape[1], 64, seed, 61))


def search_toy(out, toy, arm, iseed, sseed, metrics, scales, frames):
    path = out / ("blind" if arm == "I" else "oracle_search") / toy / f"i{iseed}_s{sseed}.npz"
    if path.is_file(): return
    M = ct.registry(); arr = {}; rec = []
    for v in (frames if arm == "I" else ("T",)):
        for sc in scales:
            e = engine(out, toy, arm, v, sc, iseed); t0 = time.time()
            for mid in metrics:
                z = solve(lambda R: M[mid](e.F(np.asarray(R))), e.k, sseed, "P"); tag = f"r{len(rec)}"
                if z["R"] is not None: arr[tag] = np.asarray(z["R"])
                rec.append(dict(tag=tag, metric=mid, measure=sc, variant=v, status=z["status"], loss=float(z["f"]) if z["R"] is not None else None, n=int(z["n_evals"])))
            print("search", arm, toy, v, sc, f"{time.time()-t0:.0f}s", flush=True)
    write_npz(path, **arr, rows=np.array(json.dumps(rec)), code=np.array(code_digest()))


def evaluate_c(out, models, iseed, sseed):
    import pandas as pd
    from wave2.evaluate_recovery import matched
    man = json.loads((out / "results" / f"lock_i{iseed}_s{sseed}.json").read_text()); M = ct.registry(); R_ = []; O_ = []; mats = {}
    for toy in models:
        f = out / "blind" / toy / f"i{iseed}_s{sseed}.npz"
        if sha256(f) != man[toy]: raise ValueError("changed after lock")
        pl = load_pl(out, toy); ev = load_ev(out, toy); te = ev["test"]; T = ev["T"][te]; tr = pl.splits["train"]; tm, ts = ev["T"][tr].mean(0), ev["T"][tr].std(0); sup = {}
        for v in VARIANTS:
            c0, s0 = frame(pl, v); V = (pl.z[te] - c0) / s0; st = ev[v + "|R_star"]; sup[v] = (V, st, matched(T, V @ st.T))
        for arm, ff in (("I", f), ("O", out / "oracle_search" / toy / f"i{iseed}_s{sseed}.npz")):
            if not ff.is_file(): continue
            eng = {}
            with np.load(ff) as a:
                for d in json.loads(str(a["rows"])):
                    for v in ([d["variant"]] if arm == "I" else VARIANTS):
                        V, st, s = sup[v]; r = dict(toy=toy, metric=d["metric"], measure=d["measure"], variant=v, status=d["status"], supervised_MCC=s["MCC"], pass_lab05=False)
                        if d["tag"] in a.files:
                            R = a[d["tag"]]; q = matched(T, V @ (R if arm == "I" else R @ st).T)
                            r.update(MCC=q["MCC"], MCC_min=q["min"], leak_max=q["leak_max"], MCC_gap=s["MCC"] - q["MCC"], pass_lab05=bool(s["MCC"] - q["MCC"] <= .05 and q["leak_max"] < threshold(toy)))
                            if arm == "I":
                                kk = (v, d["measure"])
                                if kk not in eng: eng[kk] = engine(out, toy, "I", v, d["measure"], iseed)
                                r["dL_vs_Rstar"] = d["loss"] - M[d["metric"]](eng[kk].F(st)); mats[f"{toy}|{d['measure']}|{v}|{d['metric']}"] = q["signed"]
                            else:
                                i = matched(T, ((T - tm) / ts) @ R.T); r.update(ideal_MCC=i["MCC"], ideal_leak=i["leak_max"], practical=bool(i["MCC"] >= .95 and i["leak_max"] < .2 and r["pass_lab05"]))
                        (R_ if arm == "I" else O_).append(r)
    d = pd.DataFrame(R_); atomic_csv(out / "results" / f"blind_i{iseed}_s{sseed}.csv", d); write_npz(out / "results" / f"corr_i{iseed}_s{sseed}.npz", **mats)
    c = d.groupby(["metric", "measure", "variant"], as_index=False).agg(models=("toy", "nunique"), passed=("pass_lab05", "sum"), median_MCC=("MCC", "median"), worst_gap=("MCC_gap", "max"))
    c = c.sort_values(["passed", "median_MCC"], ascending=False); atomic_csv(out / "results" / f"coverage_i{iseed}_s{sseed}.csv", c); print(c.head(20).to_string(index=False))
    if O_:
        o = pd.DataFrame(O_); atomic_csv(out / "results" / f"oracle_i{iseed}_s{sseed}.csv", o)
        print(o.groupby(["metric", "measure", "variant"]).practical.agg(["sum", "size"]).sort_values("sum", ascending=False).head(12).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("stage", choices=("blind", "oracle", "lock", "evaluate")); ap.add_argument("--run-id", default="W6C")
    ap.add_argument("--model", nargs="+", default=list(MODELS)); ap.add_argument("--seed", type=int, default=31); ap.add_argument("--search-seed", type=int, default=31)
    ap.add_argument("--metric", nargs="+"); ap.add_argument("--scale", nargs="+", default=list(SCALES)); ap.add_argument("--frame", nargs="+", default=list(VARIANTS))
    ap.add_argument("--correct", choices=("d0",)); a = ap.parse_args(); out = OUTROOT / a.run_id; globals()["CORRECT"] = a.correct
    if a.stage == "blind": blind_guard()
    if a.stage in ("blind", "oracle"):
        for t in a.model: search_toy(out, t, "I" if a.stage == "blind" else "O", a.seed, a.search_seed, a.metric or list(ct.registry()), a.scale, a.frame)
    elif a.stage == "lock":
        write_json(out / "results" / f"lock_i{a.seed}_s{a.search_seed}.json", {t: sha256(out / "blind" / t / f"i{a.seed}_s{a.search_seed}.npz") for t in a.model}); print("locked", len(a.model))
    else: evaluate_c(out, a.model, a.seed, a.search_seed)


if __name__ == "__main__": main()
