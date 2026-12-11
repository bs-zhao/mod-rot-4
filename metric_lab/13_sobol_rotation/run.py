"""Lab 13 stage runner (README sections 7-10).  Run from anywhere; writes only under
outputs/metric_lab/13_sobol_rotation/<run-id>/.

prepare | cache (--arm I|O --measure G|L) | direct | screen | rank | shortlist |
blind | oracle-search | lock | evaluate | report

Blind stages (cache --arm I, blind) install a file-open firewall and never import
eval_only, oracle_surface or model_specs.  Screen/rank/shortlist/evaluate are
development / evaluation stages that read truth and are labelled as such.
"""
import argparse, itertools, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sobolrot.common import *                                    # noqa: F401,F403
from sobolrot.pce import Rotator, fit_coefficients, predict, multi_indices
from sobolrot.features import Structure, xbasis, features
from sobolrot.metrics import Registry


def blind_guard():
    banned = ("/eval_only/", "/s8_supervised_rotation/", "/s8_2_supervised_rotation/", "/s9_rotation", "/s9_2_rotation",
              "/models/generate/", "/cache/o/", "/oracle", "/screen/", "/results/")
    def audit(event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)): return
        s = os.fsdecode(args[0]).replace("\\", "/").lower()
        if any(b in s for b in banned) and "sobolrot/eval_only" not in s:
            raise PermissionError("truth firewall: " + s)
    sys.addaudithook(audit)
    for mod in list(sys.modules):
        if mod.startswith("sobolrot.eval_only") or mod in ("oracle_surface", "modrot4.model_specs"):
            raise RuntimeError("truth module imported before blind stage: " + mod)


# ---------------------------------------------------------------------------- prepare
def prepare_all(out, models):
    for toy in models:
        m = l12.prepare(out, toy); f = out / "manifest" / (toy + ".json")
        m["lab13_code"] = code_digest(); m["config"] = CONFIG
        if f.exists():
            old = json.loads(f.read_text())
            if {k: v for k, v in old.items() if k != "lab13_code"} != {k: v for k, v in m.items() if k != "lab13_code"}:
                raise ValueError("input manifest changed; use a new run-id")
        write_json(f, m); print("prepared", toy, m["k"], m["p"], flush=True)


# ---------------------------------------------------------------------------- cache (fit PCE)
def decoder_fn(pl, center, scale):
    from wave4_2.surfaces import DecoderSurface
    surf = DecoderSurface(pl)
    def f(V, Xs):                        # V: n x k frame coordinates; Xs: m x p standardised -> n x m
        n, m = len(V), len(Xs); Z = center + scale * V
        zz = np.repeat(Z, m, 0); xx = np.tile(Xs, (n, 1)); out = []
        for i in range(0, len(zz), 200000):
            out.append(surf.predict(zz[i:i + 200000], xx[i:i + 200000]))
        return np.concatenate(out).reshape(n, m)
    return f


def build_cache(out, toy, arm, measure, variant, seed):
    file = cache_file(out, toy, arm, measure, variant, seed)
    if file.is_file():
        print("reuse", file, flush=True); return
    pl = load_pl(out, toy); src = json.loads((out / "manifest" / (toy + ".json")).read_text())
    if sha256(path_for(out, toy)) != src["payload_sha256"]: raise ValueError("payload changed")
    cfg = CONFIG[measure]; k = pl.k; D = cfg["D"]; kind = cfg["kind"]
    A = multi_indices(k, D); P = len(A); rho = 1.0 if kind == "hermite" else np.sqrt(k)
    Xraw, Xs = x_panel(pl, seed); m = len(Xs)
    tr = np.asarray(pl.splits["train"], int)
    meta = dict(code=code_digest(), toy=toy, arm=arm, measure=measure, variant=variant, seed=seed, k=k, D=D, kind=kind,
                P=P, m=m, payload_sha256=src["payload_sha256"], config=cfg)
    if arm == "I":
        center, scale = frame(pl, variant); V = (pl.z - center) / scale; Vtr = V[tr]
        pooled = float(np.sqrt(np.mean(Vtr.var(0))))
        if measure == "G":
            anchors = Vtr.mean(0)[None]; h = np.array([pooled * cfg["scale"]])
        else:
            ids = anchor_ids(pl, seed, cfg["n_anchor"]); anchors = V[ids]; h = np.full(len(ids), cfg["h_target"] * pooled)
            meta["anchor_ids"] = ids.tolist()
        fn = decoder_fn(pl, center, scale)
        evalf = lambda Vpts: fn(Vpts, Xs)
        meta.update(pooled_sd=pooled)
    elif arm == "B":
        # EVAL-ONLY affine bridge (W6-05): true eta composed with the TRAIN least-squares map T_std ~ V B + b,
        # on exactly the inferred-arm measure (same frame, centre/anchors, h).  Never a deployment input.
        from sobolrot.eval_only.oracle import support_box, batched_oracle
        ev = load_ev(out, toy); T = ev["T"]; lo, hi, tm, ts = support_box(toy, T[tr]); Ls = (T - tm) / ts
        center, scale = frame(pl, variant); V = (pl.z - center) / scale; Vtr = V[tr]
        X1 = np.column_stack([Vtr, np.ones(len(Vtr))]); coef = np.linalg.lstsq(X1, Ls[tr], rcond=None)[0]
        Bm, b0 = coef[:-1], coef[-1]
        r2 = 1 - ((X1 @ coef - Ls[tr]) ** 2).sum(0) / ((Ls[tr] - Ls[tr].mean(0)) ** 2).sum(0)
        pooled = float(np.sqrt(np.mean(Vtr.var(0))))
        if measure == "G":
            anchors = Vtr.mean(0)[None]; h = np.array([pooled * cfg["scale"]])
        else:
            ids = anchor_ids(pl, seed, cfg["n_anchor"]); anchors = V[ids]; h = np.full(len(ids), cfg["h_target"] * pooled)
        g = batched_oracle(toy, pl, tm, ts, T[tr[:4]], Xraw[:16])
        def evalf(Vpts):
            n = len(Vpts); Tp = Vpts @ Bm + b0
            if np.any(Tp < lo) or np.any(Tp > hi): raise ValueError("bridge leaves true support")
            W = np.column_stack([np.repeat(Tp, m, 0), np.tile(Xs, (n, 1))])
            return g(W).reshape(n, m)
        # keep only anchors whose whole fitting ball maps inside the support (diagnostic rule, recorded)
        rad = np.sqrt(k) if kind == "legendre" else 4.0
        spread = rad * np.linalg.norm(Bm, 2)
        keep = [i for i in range(len(anchors)) if np.all(anchors[i] @ Bm + b0 - spread * h[i] > lo) and np.all(anchors[i] @ Bm + b0 + spread * h[i] < hi)]
        meta.update(bridge_r2=r2.tolist(), bridge_sv=np.linalg.svd(Bm, compute_uv=False).tolist(), anchors_kept=len(keep), anchors_total=len(anchors))
        if not keep:
            write_json(file.with_suffix(".json"), dict(status="NOT_APPLICABLE", reason="bridged measure leaves true support", **meta))
            print("B not applicable", toy, measure, variant, flush=True); return
        anchors, h = anchors[keep], h[keep]
    else:
        from sobolrot.eval_only.oracle import support_box, batched_oracle
        ev = load_ev(out, toy); T = ev["T"]
        lo, hi, tm, ts = support_box(toy, T[tr]); L = (T - tm) / ts
        bounded = np.isfinite(lo) | np.isfinite(hi)
        if measure == "G":
            if bounded.any():
                write_json(file.with_suffix(".json"), dict(status="NOT_APPLICABLE", reason="bounded true support; M01-G Oracle undefined", **meta))
                print("O G not applicable", toy, flush=True); return
            anchors = np.zeros((1, k)); h = np.array([cfg["scale"]])
        else:
            ids = anchor_ids(pl, seed, cfg["n_anchor"]); anchors = L[ids]
            d = np.min(np.minimum(np.where(np.isfinite(lo), anchors - lo, np.inf), np.where(np.isfinite(hi), hi - anchors, np.inf)), 1)
            h = np.minimum(cfg["h_target"], .95 * d / np.sqrt(k))
            if np.any(h <= 0): raise ValueError("anchor on boundary")
            meta.update(anchor_ids=ids.tolist(), h=h.tolist(), d_boundary=np.where(np.isfinite(d), d, -1).tolist())
        g = batched_oracle(toy, pl, tm, ts, T[tr[:4]], Xraw[:16])
        def evalf(Vpts):
            n = len(Vpts); W = np.column_stack([np.repeat(Vpts, m, 0), np.tile(Xs, (n, 1))])
            return g(W).reshape(n, m)
    n_fit = CONFIG["fit_mult"] * P; n_val = CONFIG["val_mult"] * P
    Wf = fit_points(kind, k, n_fit, seed, 1); Wv = fit_points(kind, k, n_val, seed, 2)
    if kind == "legendre":                         # validation on the actual targets: rotated unit cubes
        rng = np.random.default_rng([seed, 13, 21]); Uc = rng.uniform(-1, 1, (n_val, k))
        Qs = np.linalg.qr(rng.standard_normal((n_val, k, k)))[0]; Wv = np.einsum("ni,nij->nj", Uc, Qs)
    t0 = time.time(); Cs = []; num = den = 0.0; conds = []
    for a, ha in zip(anchors, h):
        Yf = evalf(a + ha * Wf); Yv = evalf(a + ha * Wv)
        if not (np.all(np.isfinite(Yf)) and np.all(np.isfinite(Yv))): raise FloatingPointError("nonfinite surface")
        C, cond = fit_coefficients(Wf, Yf, A, kind, rho=rho, lam=CONFIG["ridge"]); conds.append(cond)
        pv = predict(C, Wv, A, kind, rho=rho)
        num += float(((pv - Yv) ** 2).sum()); den += float(((Yv - Yv.mean(0)) ** 2).sum()); Cs.append(C)
    C = np.stack(Cs, 1).reshape(P, -1)            # P x (na*m), anchor-major
    psi = xbasis(Xs)
    meta.update(n_anchor=len(anchors), h_stats=[float(h.min()), float(np.median(h)), float(h.max())],
                val_rel_err=num / max(den, 1e-300), fit_cond_max=float(max(conds)), n_fit=n_fit, n_val=n_val,
                forward_rows=int(len(anchors) * (n_fit + n_val) * m), seconds=time.time() - t0, status="ok")
    write_npz(file, C=C, A=A, psi=psi, anchors=anchors, h=h, X=Xraw, meta=np.array(json.dumps(meta, allow_nan=False)))
    print(f"cached {toy} {arm}{measure} {variant} P={P} na={len(anchors)} m={m} val_rel_err={meta['val_rel_err']:.2e} {meta['seconds']:.1f}s", flush=True)


class Engine:
    """Rotation -> FeatureSet for one cache."""
    def __init__(self, cache):
        md = cache["meta"]; self.k = md["k"]; self.na = md["n_anchor"]; self.m = md["m"]
        self.C = cache["C"]; self.rot = Rotator(self.k, md["D"], md["kind"])
        self.S = Structure(cache["A"], cache["psi"])
    def F(self, R):
        return features(self.rot.rotate(self.C, R).reshape(-1, self.na, self.m), self.S)


def haar(k, n, seed, tag):
    rng = np.random.default_rng([seed, 13, tag, k])
    Q, R = np.linalg.qr(rng.standard_normal((n, k, k)))
    return Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]


def calibration(reg, eng, seed):
    return reg.calibrate([eng.F(Q) for Q in haar(eng.k, 64, seed, 61)])


# ---------------------------------------------------------------------------- direct E01 agreement (estimator diagnostics)
def direct_check(out, toy, seed):
    """Decoder M01-G at identity: direct pick-freeze pure/total Sobol (orders 1-2) vs PCE. Blind quantities only."""
    from sobolrot.direct import sobol_direct, pce_sobol
    import pandas as pd
    rows = []
    for variant in VARIANTS:
        c = load_cache(cache_file(out, toy, "I", "G", variant, seed)); md = c["meta"]
        pl = load_pl(out, toy); center, scale = frame(pl, variant)
        Xraw, Xs = x_panel(pl, seed); fn = decoder_fn(pl, center, scale)
        V = (pl.z - center) / scale; tr = np.asarray(pl.splits["train"], int)
        a = V[tr].mean(0); h = md["pooled_sd"] * CONFIG["G"]["scale"]
        f = lambda W: fn(a + h * W, Xs)
        d = sobol_direct(f, md["k"], n_log2=11, seed=seed, kind="gaussian", max_order=2)
        p = pce_sobol(c["C"], c["A"])
        for S in d["pure"]:
            rows.append(dict(toy=toy, variant=variant, subset="-".join(map(str, S)), direct_pure=d["pure"][S], pce_pure=p["pure"][S],
                             direct_total=d["total"][S], pce_total=p["total"][S], direct_var=d["var"], pce_var=p["var"]))
    atomic_csv(out / "direct" / f"{toy}_i{seed}.csv", pd.DataFrame(rows)); print("direct", toy, flush=True)


# ---------------------------------------------------------------------------- screen (development: reads R*)
def sweep(k):
    from wave2.optimizers import givens
    Q, group, angle = [], [], []
    for n in range(2, k + 1):
        for ix in itertools.combinations(range(k), n):
            for a in range(0, 91, 15):
                R = np.eye(k)
                for i, j in itertools.combinations(ix, 2): R = givens(k, i, j, np.deg2rad(a)) @ R
                Q.append(R); group.append("-".join(map(str, ix))); angle.append(a)
    return np.array(Q), np.array(group), np.array(angle)


def curve_flags(y):
    ok = np.isfinite(y).all(1); yy = np.where(np.isfinite(y), y, 0)
    tol = 1e-9 * np.maximum(1., np.max(np.abs(yy), axis=1))
    flat = (np.ptp(yy, axis=1) <= tol) | ~ok
    mn = np.min(yy, axis=1); tied = yy <= mn[:, None] + tol[:, None]
    p = ok & ~flat & ~tied[:, 1:6].any(1); mg = ok & ~flat & ~tied[:, 2:5].any(1)
    return dict(perfect=bool(p.all()), marginal=bool(mg.all()), frac=float(mg.mean()), flat_frac=float(flat.mean()), valid=bool(ok.all()))


def caches_for(out, toy, seed):
    lst = []
    for arm, measure, variant in [("O", "L", "T"), ("O", "G", "T"), ("I", "L", "s9"), ("I", "L", "s9_2"), ("I", "G", "s9"), ("I", "G", "s9_2")]:
        f = cache_file(out, toy, arm, measure, variant, seed)
        if f.is_file(): lst.append((arm, measure, variant, f))
    return lst


def screen(out, toy, seed, nprobe=128):
    import pandas as pd
    from scipy.stats import spearmanr
    reg = Registry(); ids = reg.ids; ev = load_ev(out, toy)
    k = load_pl(out, toy).k; Q, grp, ang = sweep(k); P = haar(k, nprobe, seed, 81); rot = np.concatenate([Q, P]); n = len(Q)
    vals = {}
    for arm, measure, variant, f in caches_for(out, toy, seed):
        c = load_cache(f); eng = Engine(c); b = reg.bind(calibration(reg, eng, seed))
        star = np.eye(k) if arm == "O" else ev[variant + "|R_star"]
        vals[(arm, measure, variant)] = np.array([reg.evaluate_all(eng.F(q @ star), b) for q in rot], np.float32)
    rows = []
    for (arm, measure, variant), Y in vals.items():
        for j, mid in enumerate(ids):
            y = Y[:n, j].astype(float); fl = curve_flags(y.reshape(-1, 7))
            pb = float(np.mean(Y[n:, j] < y[0] - 1e-9 * max(1., abs(y[0])))) if np.isfinite(Y[:, j]).all() else np.nan
            r = dict(toy=toy, seed=seed, arm=arm, measure=measure, variant=variant, metric=mid, **fl, probe_better=pb)
            O = vals.get(("O", measure, "T"))
            if arm == "I" and O is not None:
                o = O[:, j].astype(float); i = Y[:, j].astype(float)
                if np.isfinite(o).all() and np.isfinite(i).all() and o.std() > 1e-12 and i.std() > 1e-12:
                    r.update(pearson=float(np.corrcoef(o, i)[0, 1]), spearman=float(spearmanr(o, i).statistic))
            rows.append(r)
    atomic_csv(out / "screen" / toy / f"i{seed}.csv", pd.DataFrame(rows))
    write_npz(out / "screen" / toy / f"i{seed}_curves.npz", metrics=np.array(ids), Q=rot, group=grp, angle=ang,
              **{"|".join(kk): v for kk, v in vals.items()})
    print("screen", toy, list(vals), flush=True)


def rank(out, models, seed):
    import pandas as pd
    d = pd.concat([pd.read_csv(out / "screen" / t / f"i{seed}.csv") for t in models], ignore_index=True)
    reg = Registry(); fam = {m: v["family"] for m, v in reg.meta.items()}
    d["family"] = d.metric.map(fam)
    a = d.groupby(["arm", "measure", "variant", "metric", "family"], as_index=False).agg(
        n=("toy", "nunique"), perfect=("perfect", "sum"), marginal=("marginal", "sum"), mean_frac=("frac", "mean"),
        probe_better=("probe_better", "mean"), valid=("valid", "sum"), pearson=("pearson", "median"))
    a = a.sort_values(["arm", "measure", "variant", "marginal", "mean_frac", "probe_better"], ascending=[True, True, True, False, False, True])
    atomic_csv(out / "results" / "screen_rank.csv", a)
    for key, g in a.groupby(["arm", "measure", "variant"]):
        print(key, "models", int(g.n.max()))
        print(g.head(8)[["metric", "marginal", "perfect", "mean_frac", "probe_better", "valid", "pearson"]].to_string(index=False))
    return a


def shortlist(out, models, seed, top):
    import pandas as pd
    a = rank(out, models, seed); N = len(models); picks = {}
    def add(rows, lane):
        for _, r in rows.iterrows(): picks.setdefault((r.metric, r.measure, r.variant), []).append(lane)
    I = a[(a.arm == "I") & (a.n == N)]
    for (measure, variant), g in I.groupby(["measure", "variant"]):
        g = g[(g.valid == N) & (g.family != "S-global") | (g.valid == N)]
        add(g.sort_values(["marginal", "mean_frac", "probe_better", "metric"], ascending=[False, False, True, True]).head(top), "inferred")
        add(g.sort_values(["marginal", "mean_frac", "metric"], ascending=[False, False, True]).groupby("family").head(1), "family_champion")
    O = a[(a.arm == "O") & (a.measure == "L") & (a.n == N) & (a.valid == N)]
    for _, r in O.sort_values(["marginal", "mean_frac", "probe_better", "metric"], ascending=[False, False, True, True]).head(top).iterrows():
        for variant in VARIANTS:
            picks.setdefault((r.metric, "L", variant), []).append("oracle")
            picks.setdefault((r.metric, "G", variant), []).append("oracle")
    out_j = dict(code=code_digest(), models=list(models), seed=seed,
                 rule="development selection on the whole 30-model panel (truth-labelled screen); blind numerical search sees no truth",
                 candidates=[dict(metric=m, measure=me, variant=v, lanes=l) for (m, me, v), l in sorted(picks.items())])
    write_json(out / "shortlist.json", out_j); print("shortlist", len(picks), "metric x measure x frame configurations", flush=True)


# ---------------------------------------------------------------------------- blind / oracle search
def solve(L, k, seed, budget):
    sys.path.insert(0, str(ROOT / "metric_lab/12_functional_structure"))
    import search as l12search
    return l12search.solve(L, k, seed, budget)


def solve_stage(out, toy, arm, iseed, sseed, budget, candidates):
    root = out / {"I": "blind", "O": "oracle_search", "B": "bridge_search"}[arm]
    path = root / toy / f"i{iseed}_s{sseed}_{budget}.npz"
    if path.is_file():
        print("reuse", path, flush=True); return
    reg = Registry(); arrays = {}; rows = []
    groups = {}
    for j, cnd in enumerate(candidates):
        variant = cnd["variant"] if arm in ("I", "B") else "T"
        groups.setdefault((cnd["measure"], variant), []).append((j, cnd))
    for (measure, variant), lst in groups.items():
        f = cache_file(out, toy, arm, measure, variant, iseed)
        if not f.is_file():
            for j, cnd in lst:
                rows.append(dict(tag=f"r{j:04d}", **cnd, status="NOT_APPLICABLE" if f.with_suffix(".json").is_file() else "missing_cache"))
            continue
        c = load_cache(f); eng = Engine(c); bound = reg.bind(calibration(reg, eng, iseed)); k = eng.k
        for j, cnd in lst:
            fn = bound[cnd["metric"]]
            def L(R, fn=fn):
                with np.errstate(all="ignore"):
                    v = fn(eng.F(R))
                return v if v is not None and np.isfinite(v) else np.nan
            t0 = time.time(); z = solve(L, k, sseed, budget); tag = f"r{j:04d}"
            if z["R"] is not None:
                R = np.asarray(z["R"]); err = float(np.linalg.norm(R @ R.T - np.eye(k)))
                if err > 1e-8: raise ValueError("non-orthogonal R")
                arrays[tag + "|R"] = R
            if z["finalists"]:
                arrays[tag + "|finalists"] = np.stack([q["Q"] for q in z["finalists"]])
                arrays[tag + "|final_loss"] = np.array([q["f"] for q in z["finalists"]])
            fin = lambda x: float(x) if x is not None and np.isfinite(x) else None
            rows.append(dict(tag=tag, **cnd, status=z["status"], loss=fin(z["f"]), spread=fin(z["spread"]), n_evals=int(z["n_evals"]), seconds=time.time() - t0))
        print(arm, toy, measure, variant, "done", len(lst), flush=True)
    settings = dict(code=code_digest(), toy=toy, arm=arm, iseed=iseed, sseed=sseed, budget=budget, candidates=candidates)
    write_npz(path, **arrays, settings=np.array(json.dumps(settings)), rows=np.array(json.dumps(rows, allow_nan=False)))


def lock(out, models, iseed, sseed, budget):
    files = [out / "blind" / t / f"i{iseed}_s{sseed}_{budget}.npz" for t in models]
    missing = [str(f) for f in files if not f.is_file()]
    if missing: raise FileNotFoundError(missing)
    caches = {}
    for t in models:
        for measure in ("G", "L"):
            for v in VARIANTS:
                f = cache_file(out, t, "I", measure, v, iseed)
                if f.is_file(): caches[f.relative_to(out).as_posix()] = sha256(f)
    man = dict(code=code_digest(), models=list(models), iseed=iseed, sseed=sseed, budget=budget, caches=caches,
               files=[dict(file=f.relative_to(out).as_posix(), sha256=sha256(f)) for f in files])
    write_json(out / "results" / "blind_lock.json", man); print("locked", len(files), flush=True)


def evaluate(out):
    import pandas as pd
    from wave2.evaluate_recovery import matched
    from wave2.optimizers import rel_dist, d_sp
    man = json.loads((out / "results" / "blind_lock.json").read_text())
    for r in man["files"]:
        if sha256(out / r["file"]) != r["sha256"]: raise ValueError("blind result changed after lock")
    reg = Registry(); rows = []; mats = {}; rots = {}; ora = []
    for toy in man["models"]:
        pl = load_pl(out, toy); ev = load_ev(out, toy); te = ev["test"]; T = ev["T"][te]
        tr = pl.splits["train"]; tm = ev["T"][tr].mean(0); ts = ev["T"][tr].std(0)
        f = out / "blind" / toy / f"i{man['iseed']}_s{man['sseed']}_{man['budget']}.npz"
        sup = {}
        for v in VARIANTS:
            c0, s0 = frame(pl, v); V = (pl.z[te] - c0) / s0; sup[v] = (V, ev[v + "|R_star"], matched(T, V @ ev[v + "|R_star"].T))
        engines = {}
        with np.load(f, allow_pickle=False) as a:
            for d in json.loads(str(a["rows"])):
                v = d["variant"]; V, star, s = sup[v]
                rid = f"{toy}|{d['measure']}|{v}|{d['metric']}"
                row = dict(toy=toy, measure=d["measure"], variant=v, metric=d["metric"], status=d["status"], L_hat=d.get("loss"),
                           supervised_MCC=s["MCC"], supervised_leak=s["leak_max"], pass_lab05=False)
                if d["tag"] + "|R" in a.files:
                    R = a[d["tag"] + "|R"]; r = matched(T, V @ R.T); gap = s["MCC"] - r["MCC"]
                    key = (d["measure"], v)
                    if key not in engines:
                        engines[key] = Engine(load_cache(cache_file(out, toy, "I", d["measure"], v, man["iseed"])))
                        engines[key] = (engines[key], reg.bind(calibration(reg, engines[key], man["iseed"])))
                    eng, b = engines[key]
                    with np.errstate(all="ignore"): Ls = b[d["metric"]](eng.F(star))
                    row.update(MCC=r["MCC"], MCC_min=r["min"], leak_max=r["leak_max"], leak_mean=r["leak_mean"], MCC_gap=gap,
                               dist_to_Rstar=rel_dist(R, star), L_Rstar=Ls, dL_vs_Rstar=(d["loss"] - Ls) if d.get("loss") is not None else np.nan,
                               pass_lab05=bool(gap <= .05 and r["leak_max"] < threshold(toy)),
                               pass_leak20=bool(gap <= .05 and r["leak_max"] < .2), pass_leak30=bool(gap <= .05 and r["leak_max"] < .3),
                               pass_gap02=bool(gap <= .02 and r["leak_max"] < threshold(toy)))
                    row["failure_type"] = "pass" if row["pass_lab05"] else (
                        "objective prefers wrong (L < L(R*))" if d["loss"] < Ls - 1e-9 * max(1, abs(Ls)) else "search/ambiguous (L >= L(R*))")
                    mats[rid] = r["signed"]; rots[rid] = R
                rows.append(row)
        fo = out / "oracle_search" / toy / f"i{man['iseed']}_s{man['sseed']}_{man['budget']}.npz"
        if fo.is_file():
            with np.load(fo, allow_pickle=False) as a:
                for d in json.loads(str(a["rows"])):
                    r0 = dict(toy=toy, measure=d["measure"], variant=d["variant"], metric=d["metric"], status=d["status"], practical=False)
                    if d["tag"] + "|R" in a.files:
                        Q = a[d["tag"] + "|R"]; ideal = matched(T, ((T - tm) / ts) @ Q.T)
                        V, star, s = sup[d["variant"]]; trans = matched(T, V @ star.T @ Q.T)
                        r0.update(d_sp=d_sp(Q), ideal_MCC=ideal["MCC"], ideal_leak=ideal["leak_max"], transfer_MCC=trans["MCC"], transfer_leak=trans["leak_max"],
                                  practical=bool(ideal["MCC"] >= .95 and ideal["leak_max"] < .2 and s["MCC"] - trans["MCC"] <= .05 and trans["leak_max"] < threshold(toy)))
                    ora.append(r0)
        print("evaluated", toy, flush=True)
    atomic_csv(out / "results" / "blind_recovery.csv", pd.DataFrame(rows))
    if ora: atomic_csv(out / "results" / "oracle_global_recovery.csv", pd.DataFrame(ora))
    write_npz(out / "results" / "recovery_correlations.npz", **mats); write_npz(out / "results" / "found_rotations.npz", **rots)


def bridge_eval(out, models, iseed, sseed, budget):
    """EVAL-ONLY: recovery of rotations found on the affine-bridged true function; loss at R* on the same cache."""
    import pandas as pd
    from wave2.evaluate_recovery import matched
    reg = Registry(); rows = []
    for toy in models:
        f = out / "bridge_search" / toy / f"i{iseed}_s{sseed}_{budget}.npz"
        if not f.is_file(): continue
        pl = load_pl(out, toy); ev = load_ev(out, toy); te = ev["test"]; T = ev["T"][te]
        c0, s0 = frame(pl, "s9_2"); V = (pl.z[te] - c0) / s0; star = ev["s9_2|R_star"]; sup = matched(T, V @ star.T)
        with np.load(f, allow_pickle=False) as a:
            for d in json.loads(str(a["rows"])):
                r = dict(toy=toy, measure=d["measure"], metric=d["metric"], status=d["status"], supervised_MCC=sup["MCC"])
                if d["tag"] + "|R" in a.files:
                    R = a[d["tag"] + "|R"]; m = matched(T, V @ R.T)
                    cf = cache_file(out, toy, "B", d["measure"], "s9_2", iseed); eng = Engine(load_cache(cf)); b = reg.bind(calibration(reg, eng, iseed))
                    with np.errstate(all="ignore"): Ls = b[d["metric"]](eng.F(star))
                    r.update(MCC=m["MCC"], leak_max=m["leak_max"], pass_lab05=bool(sup["MCC"] - m["MCC"] <= .05 and m["leak_max"] < threshold(toy)),
                             L_found=d["loss"], L_Rstar=Ls, prefers_wrong=bool(d["loss"] < Ls - 1e-9 * max(1, abs(Ls))))
                rows.append(r)
    atomic_csv(out / "results" / "bridge_recovery.csv", pd.DataFrame(rows)); print(pd.DataFrame(rows).to_string())


def report(out):
    import pandas as pd
    d = pd.read_csv(out / "results" / "blind_recovery.csv")
    a = d.groupby(["metric", "measure", "variant"], as_index=False).agg(
        models=("toy", "nunique"), passed=("pass_lab05", "sum"), median_MCC=("MCC", "median"), worst_gap=("MCC_gap", "max"),
        worst_leak=("leak_max", "max"), wrong_objective=("failure_type", lambda s: int((s == "objective prefers wrong (L < L(R*))").sum())))
    a = a.sort_values(["passed", "median_MCC"], ascending=False)
    atomic_csv(out / "results" / "fixed_coverage.csv", a)
    print(a.head(25).to_string(index=False), flush=True)
    o = out / "results" / "oracle_global_recovery.csv"
    if o.exists():
        od = pd.read_csv(o)
        s = od.groupby(["metric", "measure", "variant"], as_index=False).agg(models=("toy", "nunique"), practical=("practical", "sum"))
        atomic_csv(out / "results" / "oracle_coverage.csv", s.sort_values("practical", ascending=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "cache", "direct", "screen", "rank", "shortlist", "blind", "oracle-search", "bridge-search", "bridge-eval", "lock", "evaluate", "report"))
    ap.add_argument("--run-id", default="W6A")
    ap.add_argument("--model", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--arm", choices=("I", "O", "B"), default="I")
    ap.add_argument("--measure", nargs="+", choices=("G", "L"), default=["G", "L"])
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--search-seed", type=int, default=31)
    ap.add_argument("--budget", choices=("P", "S0", "S1"), default="P")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--shortlist-from")
    ap.add_argument("--metric", nargs="+")
    a = ap.parse_args()
    if Path(a.run_id).name != a.run_id: ap.error("run-id must be a simple name")
    out = OUTROOT / a.run_id
    if a.stage == "prepare": prepare_all(out, a.model)
    elif a.stage == "cache":
        if a.arm == "I": blind_guard()
        for toy in a.model:
            for measure in a.measure:
                for v in {"I": VARIANTS, "O": ("T",), "B": ("s9_2",)}[a.arm]:
                    build_cache(out, toy, a.arm, measure, v, a.seed)
    elif a.stage == "direct":
        for toy in a.model: direct_check(out, toy, a.seed)
    elif a.stage == "screen":
        for toy in a.model: screen(out, toy, a.seed)
    elif a.stage == "rank": rank(out, a.model, a.seed)
    elif a.stage == "shortlist": shortlist(out, a.model, a.seed, a.top)
    elif a.stage in ("blind", "oracle-search"):
        src = out / "shortlist.json" if not a.shortlist_from else OUTROOT / a.shortlist_from / "shortlist.json"
        if a.metric:
            cands = [dict(metric=m, measure=me, variant=v) for m in a.metric for me in a.measure for v in VARIANTS]
        else:
            if a.stage == "blind":           # read shortlist BEFORE installing firewall would be equivalent; it carries no truth arrays
                pass
            cands = [dict(metric=c["metric"], measure=c["measure"], variant=c["variant"]) for c in json.loads(src.read_text())["candidates"]]
        if a.stage == "oracle-search":       # oracle search needs one entry per (metric, measure)
            seen = []; [seen.append(dict(metric=c["metric"], measure=c["measure"], variant="s9_2")) for c in cands
                        if (c["metric"], c["measure"]) not in {(s["metric"], s["measure"]) for s in seen}]
            cands = seen
        if a.stage == "blind": blind_guard()
        for toy in a.model: solve_stage(out, toy, "I" if a.stage == "blind" else "O", a.seed, a.search_seed, a.budget, cands)
    elif a.stage == "bridge-search":
        cands = [dict(metric=m, measure=me, variant="s9_2") for m in a.metric for me in a.measure]
        for toy in a.model: solve_stage(out, toy, "B", a.seed, a.search_seed, a.budget, cands)
    elif a.stage == "bridge-eval": bridge_eval(out, a.model, a.seed, a.search_seed, a.budget)
    elif a.stage == "lock": lock(out, a.model, a.seed, a.search_seed, a.budget)
    elif a.stage == "evaluate": evaluate(out)
    else: report(out)


if __name__ == "__main__":
    main()
