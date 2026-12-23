"""Lab 14 stage runner.  blind (firewalled) | lock | evaluate | archive.   See START_HERE.md"""
import argparse, json, sys, time, zipfile, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from directrot.io import *
WAVES = json.loads((LAB / "configs/waves.json").read_text(encoding="utf-8"))


def features_for(out, toy, bl, seed):
    from directrot import x_basis, subject_features as sf
    f = out / "cache/features" / toy / f"i{seed}_{FDIG}.npz"; tr = np.isin(bl.ids, bl.train); xb = x_basis.XBasis(bl.X[np.isin(bl.sid, np.where(tr)[0])])
    if not f.is_file():
        F, rel, info = sf.build(bl, xb, seed); save_npz(f, **F, **{"rel_" + q: v for q, v in rel.items()}, info=np.array(json.dumps({q: (v.tolist() if hasattr(v, "tolist") else v) for q, v in info.items()})))
    return xb, load_npz(f)


def subset(train, rule):
    """Deterministic TRAIN subject subset: rule = ["drop", f, 5] leaves fold f out, ["keep", f, 2] keeps only fold f."""
    how, f, n = rule; g = np.empty(len(train), int); g[np.random.default_rng(777 + n).permutation(len(train))] = np.arange(len(train)) % n; return np.sort(train[g != f if how == "drop" else g == f])


def fdig():
    h = hashlib.sha256()
    for n in ("x_basis.py", "subject_features.py"): h.update((LAB / "directrot" / n).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


FDIG = fdig()


def make_state(bl, xb, F, spec, frame, seed, ids, zi=False, cache={}, na=512):
    from directrot import moments, polynomial as po, latent_distribution as ld
    feat, kind = spec.split("|"); c, s = bl.frame(frame); V = (bl.Z[ids] - c) / s; V = V - ((bl.Z[bl.train] - c) / s).mean(0)
    if kind == "pce": from directrot import predictive_complexity as pc; S, info = dict(pc.state(V, F[feat][0][np.isin(bl.ids, ids)], xb, seed), curv=np.array(0.)), {}      # DM-E
    elif feat != "trial": S, info = moments.state(kind, V, F[feat][:, np.isin(bl.ids, ids)], xb, seed, n_anchor=na)
    else:                                                                                    # DM-C / DM-D: observed trials; lambda always from VAL-A, reused for the VAL-D refit
        key = (id(bl), seed % 1000)
        if key not in cache: cache.clear(); h = po.halves_of(bl, seed % 1000); cache[key] = {"h": h, "tr": po.Trials(bl, xb, h, bl.train), "va": po.Trials(bl, xb, h, bl.val_a)}
        c0 = cache[key]
        if ids is bl.train: tr, va = c0["tr"], c0["va"]; Va = (bl.Z[bl.val_a] - c) / s - ((bl.Z[bl.train] - c) / s).mean(0); S, info = po.state(kind, V, tr, xb, seed, va=va, Vva=Va, n_anchor=na); c0["lam", frame, kind] = info.get("lam")
        else:
            if "vd" not in c0: c0["vd"] = po.Trials(bl, xb, c0["h"], ids)
            S, info = po.state(kind, V, c0["vd"], xb, seed, lam=c0["lam", frame, kind], n_anchor=na)
    if zi: z, zinfo = ld.state(V, seed); S.update(z); info.update(zinfo)
    return S, info


def bound(S, k, reg="full"):
    from directrot import metrics, tensor, search
    B = metrics.Bound(metrics.REG[reg](), lambda R, need=None: tensor.features(S, R, need), float(S["curv"]), search.haar(k, 200, 4), S); return B


def blind(out, run, cfg, toys, frames, budget):
    reg = cfg.get("registry", "full"); zi = reg != "full"; na = cfg.get("anchors", 512)
    from directrot import firewall, search
    firewall.install(out); seed, ss = cfg["seed"], cfg["search_seed"]
    for toy in toys:
        bl = None
        for fr in frames:
            for spec in cfg["specs"]:
                dst = out / run / "blind" / toy / f"{fr}__{spec.replace('|', '__')}__i{seed}_s{ss}.npz"
                with Job(dst) as j:
                    if not j.todo: continue
                    t0 = time.time()
                    try:
                        if bl is None:
                            bl = Blind(out / "frozen_inputs/blind" / f"{toy}.npz")
                            if cfg.get("subset"): bl.train = subset(bl.train, cfg["subset"])                       # subject resampling check; trial features only
                            xb, F = features_for(out, toy, bl, seed)
                        S, info = make_state(bl, xb, F, spec, fr, seed, bl.train, zi, na=na); D, dinfo = make_state(bl, xb, F, spec, fr, seed + 1000, bl.val_d, zi, na=na); B = bound(S, bl.k, reg); r = search.run(B, bl.k, ss, budget); BD = bound(D, bl.k, reg)
                        n, m = r["f"].shape; FD = BD.F(r["R"].reshape(-1, bl.k, bl.k)); fd = np.stack([BD.eval(i, search.slice_F(FD, slice(q * m, (q + 1) * m))) if i in BD.reg else np.full(m, np.nan) for q, i in enumerate(r["ids"])])
                        save_npz(dst, ids=np.array(r["ids"]), R=r["R"], f=r["f"], f_D=fd, spread=r["spread"], conv=r["conv"], info=np.array(json.dumps(dict(info, n_eval=r["n"], seconds=time.time() - t0, code=code_digest(), dinfo=dinfo))), **{"S_" + q: v for q, v in S.items()})
                        print(toy, fr, spec, len(r["ids"]), f"{time.time()-t0:.0f}s", {q: round(v, 3) for q, v in info.items() if np.isscalar(v)}, flush=True)
                    except Exception as e:
                        save_json(out / run / "errors" / f"{toy}__{fr}__{spec.replace('|', '__')}.json", dict(error=repr(e), trace=traceback.format_exc())); print("ERROR", toy, fr, spec, repr(e), flush=True)


def expected(out, run, cfg): return [(t, f, s, out / run / "blind" / t / f"{f}__{s.replace('|', '__')}__i{cfg['seed']}_s{cfg['search_seed']}.npz") for t in PANEL for f in cfg.get("frames", FRAMES) for s in cfg["specs"]]


def lock(out, run, cfg):
    E = expected(out, run, cfg); d = {str(p.relative_to(out)): sha(p) for *_, p in E if p.is_file()}; miss = [str(p.relative_to(out)) for *_, p in E if not p.is_file()]; f = out / run / "locks" / ("blind_lock.json" if not miss else f"blind_lock_partial_{int(time.time())}.json")
    if f.is_file(): raise FileExistsError("already locked")
    save_json(f, dict(files=d, missing=miss, code=code_digest(), utc=time.strftime("%FT%TZ", time.gmtime()))); print("locked", len(d), "missing", len(miss))


def evaluate(out, run, cfg):
    import pandas as pd
    from directrot.eval_only.recovery import Eval
    from directrot import tensor
    L = json.loads((out / run / "locks/blind_lock.json").read_text()); rec, mats = [], {}
    for toy in PANEL:
        ev = Eval(out, toy)
        for t, fr, spec, p in expected(out, run, cfg):
            if t != toy: continue
            key = str(p.relative_to(out))
            if key not in L["files"]: continue
            if sha(p) != L["files"][key]: raise ValueError("blind file changed after lock: " + key)
            a = load_npz(p); S = {q[2:]: v for q, v in a.items() if q.startswith("S_")}; B = bound(S, ev.Rstar[fr].shape[0], cfg.get('registry', 'full')); Fs = B.F(ev.Rstar[fr][None])
            for i, m in enumerate(a["ids"]):
                m = str(m); w = dict(toy=toy, frame=fr, spec=spec, metric=m); q, C = ev.score(fr, a["R"][i, 0]); w.update(q); ls = float(B.eval(m, Fs)[0]); w.update(L=float(a["f"][i, 0]), L_Rstar=ls, dL=(float(a["f"][i, 0]) - ls) / max(float(a["spread"][i]), 1e-12), flat=bool(a["spread"][i] < 1e-9), conv=bool(a["conv"][i, 0]))
                j = int(np.nanargmin(a["f_D"][i])) if np.isfinite(a["f_D"][i]).any() else 0; w["passed_D"] = ev.score(fr, a["R"][i, j])[0]["passed"] if j else w["passed"]; rec.append(w); mats[f"{toy}|{fr}|{spec}|{m}"] = C.astype(np.float32)
        print("evaluated", toy, flush=True)
    d = pd.DataFrame(rec); r = out / run / "results"; save_csv(r / "blind_recovery.csv", d); save_npz(r / "recovery_correlations.npz", **mats); g = d.groupby(["spec", "frame", "metric"], as_index=False); c = g.agg(models=("toy", "nunique"), passed=("passed", "sum"), passed_D=("passed_D", "sum"), pass20=("pass20", "sum"), gap02=("gap02", "sum"), median_MCC=("MCC", "median"), worst_gap=("MCC_gap", "max"), flat=("flat", "sum"))
    c = c.sort_values(["passed", "median_MCC"], ascending=False); save_csv(r / "fixed_coverage.csv", c); u = d.groupby("toy").passed.agg(["sum", "size"]).reset_index(); save_csv(r / "union_coverage_diagnostic.csv", u)
    save_csv(r / "per_model_best_diagnostic.csv", d.sort_values(["passed", "MCC"], ascending=False).groupby("toy").head(1)); f = d[~d.passed].copy(); f["category"] = np.select([f.flat, ~f.conv, f.dL < -1e-3], ["flat", "not_converged", "objective_prefers_other"], "search_or_tie"); save_csv(r / "failure_categories.csv", f.groupby(["spec", "category"]).size().rename("n").reset_index())
    fam = c.assign(family=c.metric.str.extract(r"^([A-Za-z0-9]+)")[0]).groupby(["spec", "frame", "family"]).passed.agg(["max", "mean", "size"]).reset_index(); save_csv(r / "family_ablation.csv", fam)
    import pandas as pd; pd.set_option("display.width", 220); print(c.head(15).to_string(index=False)); print("union", int((u["sum"] > 0).sum()), "never", list(u.toy[u["sum"] == 0])); print(c.groupby(["spec", "frame"]).passed.agg(["max", "mean"]).to_string())


def archive(out, run):
    z = out / "archive" / f"{run}_key.zip"; z.parent.mkdir(exist_ok=True); R = out / run; keep = [p for q in ("results", "figures", "locks", "registry", "manifest", "errors", "logs") for p in (R / q).rglob("*") if p.is_file()] + [p for p in (R / "hypothesis.md", R / "summary.md") if p.is_file()]
    big = [dict(path=str(p.relative_to(out)), bytes=p.stat().st_size, sha256=sha(p)) for p in (R / "blind").rglob("*.npz")]; save_json(R / "manifest/large_files.json", big); keep.append(R / "manifest/large_files.json"); t = z.with_suffix(".tmp")
    with zipfile.ZipFile(t, "w", zipfile.ZIP_DEFLATED) as h:
        for p in dict.fromkeys(keep): h.write(p, p.relative_to(R))
    with zipfile.ZipFile(t) as h: assert h.testzip() is None; n = len(h.namelist())
    os.replace(t, z); save_json(out / "archive" / f"{run}_manifest.json", dict(zip=str(z), sha256=sha(z), files=n, bytes=z.stat().st_size, large_files=len(big))); print("archived", z, n, z.stat().st_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=("prepare", "blind", "lock", "evaluate", "archive")); ap.add_argument("--run-id"); ap.add_argument("--model", nargs="+", default=PANEL); ap.add_argument("--frame", nargs="+", default=list(FRAMES)); ap.add_argument("--budget", default="P"); a = ap.parse_args(); src, out = paths()
    if a.stage == "prepare":
        from directrot import prepare; prepare.run(src, out, a.model)
    else:
        cfg = WAVES[a.run_id]
        if a.stage == "blind": blind(out, a.run_id, cfg, a.model, a.frame, a.budget)
        elif a.stage == "archive": archive(out, a.run_id)
        else: globals()[a.stage](out, a.run_id, cfg)
