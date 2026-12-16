"""Isolated cache and search worker. Truth is accessible only to evaluate.py."""
from pathlib import Path
import sys
from time import perf_counter

from common import FRAMES, guard, json_read, np, sha, write_json, write_npz


def work(manifest, model, out):
    import torch
    from scipy.stats import spearmanr
    from audit import frozen_paths
    from directrot import latent_distribution as zi
    from metrics_adapter import Objectives, WITH_ZI
    from paired_cache import Decoder, KEYS, cohorts, collect, draw, trace_rows
    from search_poh import library, rel_dist, select
    from structure_cache import frame_moments

    torch.set_num_threads(1)
    cfg = json_read(manifest)
    row = cfg["sources"][model]
    dfile, weights = frozen_paths(Path(cfg["frozen_root"]), model)
    guard([dfile, weights], out)
    if sha(dfile) != row["direct_sha"] or sha(weights) != row["decoder_sha"]:
        raise ValueError("Unsealed observed input or checkpoint")
    with np.load(dfile, allow_pickle=False) as a:
        if set(a.files) != KEYS:
            raise PermissionError("Unexpected data fields in blind export")
        d = dict(a)
    device = cfg["device"]
    decoder = Decoder(weights, d, device=device)
    seed, cap, trial_cap = (cfg[key] for key in ("seed", "subjects", "trials"))
    cohort = cohorts(d, seed, cap, cfg["wave"])
    Q = library(decoder.k, seed)
    examples = "C1 CR3 A3 A7 C1L CR3L A3L A7L".split()
    large_check = cfg["wave"] == "POH01" and model in examples
    panels = dict(cohort)
    if large_check:
        panels["train_large"] = cohorts(d, seed, 256, "POH01")["train"]
    cache_path = out / "cache.npz"
    ledger_path = out / "support.json"
    maps = {}
    if cache_path.exists() and ledger_path.exists() and (out / "sampled_rows.npz").exists():
        with np.load(cache_path, allow_pickle=False) as f:
            for name, value in f.items():
                split, measure, key = name.split("|")
                maps.setdefault((split,measure), {})[key] = value
        ledger = json_read(ledger_path)
        for filename in ("cache.npz", "sampled_rows.npz"):
            if sha(out / filename) != ledger["checksums"][filename]:
                raise ValueError(f"Partial cache is corrupt: {filename}")
    else:
        traces = []
        sampled = {}
        for split, ids in panels.items():
            tick = perf_counter()
            plans = draw(d, ids, 64 if split == "train_large" else trial_cap, seed)
            p = plans["paired"]
            c = plans["cartesian"]
            def geometry(sample):
                xv, v = sample.x, sample.v
                w = sample.weight
                xc = xv - w @ xv
                zc = v - w @ v
                cross = (zc.T * w) @ xc
                sx = np.sqrt(w @ (xc*xc))
                sz = np.sqrt(w @ (zc*zc))
                return w @ xv, sx, float(np.linalg.norm(cross / np.maximum(np.outer(sz, sx), 1e-300)))
            pm, ps, pc = geometry(p)
            cm, cs, cc = geometry(c)
            design = dict(x_mean_standardized_distance=float(np.linalg.norm((pm-cm) / np.maximum(ps,1e-300))),
                          x_scale_standardized_distance=float(np.linalg.norm((ps-cs) / np.maximum(ps,1e-300))),
                          paired_xz_correlation_norm=pc, cartesian_xz_correlation_norm=cc)
            for measure in cfg["measures"]:
                sample = plans[measure]
                prefix = f"{split}|{measure}|"
                sampled.update({prefix + name: a for name,a in trace_rows(d,sample).items()})
                if measure == "cartesian" and p is c and (split,"paired") in maps:
                    maps[split, measure] = maps[split, "paired"]
                    info = {k:v for k,v in traces[-1].items() if k not in {"split","measure","subjects","rows","stimulus_design"}}
                else:
                    maps[split, measure], info = collect(decoder, sample, row["x_domain"], cfg["chunk"])
                traces.append(dict(split=split, measure=measure, subjects=len(ids), rows=len(sample.v),
                                   stimulus_design=design, **info))
            print(model, split, len(ids), len(p.v), round(perf_counter()-tick,2), flush=True)
        write_npz(out / "sampled_rows.npz", **sampled)
        write_npz(cache_path, **{f"{s}|{m}|{name}": arr for (s,m), bs in maps.items() for name,arr in bs.items()})
        ledger = dict(data=traces, checksums={f:sha(out/f) for f in ("cache.npz","sampled_rows.npz")})
        write_json(ledger_path, ledger)

    arrays, rows, contrasts, stable = {}, [], [], []
    selected = {f: [m for m, frame in cfg["candidates"] if frame == f] for f in FRAMES}
    for frame in cfg["frames"]:
        if not selected[frame]:
            continue
        scale = d["scale"] if frame == "s9_2" else np.ones(decoder.k)
        zs = {}
        if WITH_ZI in selected[frame]:
            entropy_train = zi.state(d["z"][panels["train"]] / scale, seed)[0]
            zs = {part: entropy_train for part in panels}
            if "train_large" in panels:
                zs["train_large"] = zi.state(d["z"][panels["train_large"]] / scale, seed)[0]
        objectives = {}
        for (split, measure), bs in maps.items():
            transformed = frame_moments({n:b for n,b in bs.items() if n!="UX_COMMON"}, scale)
            if "UX_COMMON" in bs:
                transformed["UX_COMMON"] = bs["UX_COMMON"] * np.outer(scale, scale)[None]
            objectives[split, measure] = Objectives(transformed, zs.get(split))
        for metric in selected[frame]:
            curves, found, local = {}, {}, {}
            for measure in cfg["measures"]:
                tr, va, vd = (objectives[s,measure] for s in ("train","val_a","val_d"))
                meta, chosen, curve = select(model, metric, Q, tr, va, vd)
                tag = f"{frame}|{measure}|{metric}"
                rows.append(dict(frame=frame, measure=measure, metric=metric, **meta))
                arrays.update({tag + "|" + name: v for name,v in chosen.items()})
                arrays[tag + "|curve"] = curve
                curves[measure] = curve
                found[measure] = chosen
                if tr.ux_key in tr.blocks and "UX_COMMON" in tr.blocks:
                    common = Objectives(tr.blocks, tr.latent, common=True).measure(metric,Q)
                    local[measure] = rank_corr(curve, common, spearmanr)
                if large_check:
                    large = objectives["train_large",measure]
                    lc = large.measure(metric,Q)
                    stable.append(dict(metric=metric, frame=frame, measure=measure,
                                       curve_spearman=rank_corr(curve,lc,spearmanr),
                                       **{"relative_"+name: relative(tr.blocks[name], large.blocks[name])
                                          for name in tr.blocks if name in large.blocks}))
            if len(curves) == 2:
                a,b = (curves[m] for m in ("paired","cartesian"))
                pa,ca = (objectives["train",m].blocks for m in ("paired","cartesian"))
                p,c = (found[m].get("train") for m in ("paired","cartesian"))
                contrasts.append(dict(metric=metric, frame=frame, curve_spearman=rank_corr(a,b,spearmanr),
                                      train_R_distance=rel_dist(p,c) if p is not None and c is not None else None,
                                      paired_common_support_rank=local.get("paired"),
                                      cartesian_common_support_rank=local.get("cartesian"),
                                      **{"relative_"+name: relative(pa[name],ca[name]) for name in pa if name in ca}))
        print(model, frame, "search complete", flush=True)
    write_npz(out / "rotations.npz", **arrays)
    write_json(out / "blind.json", dict(rows=rows, contrasts=contrasts, large_check=stable, worker_sha256=sha(Path(__file__))))


def rank_corr(a,b,fn):
    if np.isfinite(a).all() and np.isfinite(b).all() and np.ptp(a)>1e-11 and np.ptp(b)>1e-11:
        return float(fn(a,b).statistic)
    return None


def relative(a,b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(a),1e-300))


if __name__ == "__main__":
    work(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
