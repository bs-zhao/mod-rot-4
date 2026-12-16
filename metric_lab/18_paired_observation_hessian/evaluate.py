"""Post-lock recovery under frozen TEST and archived supervised references."""
from importlib.metadata import version
from pathlib import Path
import sys

from common import (L14, PANEL, json_read, np, placement, read_csv, sha, unseal, write_csv, write_json, write_npz)
from metrics_adapter import batch_uu
from wave2.evaluate_recovery import matched
from wave2.optimizers import haar


BASELINE = "FC[UX.RWGL|UU.GL.S0.03]+1rho*UN.GL.S0.03+0.3ZI"
BASELINE_ROOT = L14/"outputs/metric_lab/14_direct_matrix_rotation"
STRICT_20 = {"C1","C2","C3","A2","A6","A9"}


def evaluation_data(cfg, model):
    source, truth = placement(Path(cfg["source_root"]), model)
    if sha(source) != cfg["sources"][model]["source_sha"]:
        raise ValueError("Historical observed input changed")
    with np.load(source,allow_pickle=False) as f, np.load(truth,allow_pickle=False) as e:
        split = f["split_test"]
        np.testing.assert_array_equal(split,e["test"])
        target = e["T"][split]
        z = f["z"]
        result = {}
        for frame in cfg["frames"]:
            if frame == "s9_2":
                center,scale = (e[f"{frame}|{key}"] for key in ("z_mean","z_std"))
                np.testing.assert_allclose(center,z.mean(0),rtol=1e-8,atol=1e-10)
                np.testing.assert_allclose(scale,z.std(0),rtol=1e-8,atol=1e-10)
                v = (z[split]-center)/scale
            else:
                v = z[split]
                scale = np.ones(z.shape[1])
            star = e[f"{frame}|R_star"]
            center = e[f"{frame}|z_center"]
            sup = matched(target, (v-center) @ star.T)
            result[frame] = (target,v,sup,star,scale)
    return result, sha(truth)


def summarize_match(result, mcc_sup, threshold):
    C = result["signed"]
    P = result["perm"]
    aligned = C[:,P]
    absolute = np.abs(aligned)
    k = len(C)
    diagonal = np.diag(absolute)
    off = ~np.eye(k,dtype=bool)
    leakage = absolute * off
    margins = diagonal - np.maximum(leakage.max(0),leakage.max(1))
    mcc, lo = result["MCC"],result["leak_max"]
    row = dict(MCC=mcc, MCC_min=result["min"], leak_max=lo, leak_mean=result["leak_mean"],
               leak_RMS=float(np.sqrt((absolute[off]**2).mean())), margin_min=float(margins.min()),
               margin_mean=float(margins.mean()), supervised_MCC=mcc_sup, MCC_gap=mcc_sup-mcc,
               leak_threshold=threshold, strict=bool(mcc>=mcc_sup-.05 and lo<threshold),
               practical=bool(mcc>=.80 and lo<=.40 and margins.min()>0),
               weakest70=bool(result["min"]>=.70), mcc90=bool(mcc>=.90),
               Q=mcc-lo, Q_min=float(margins.min()))
    arrays=dict(signed=C,matched_signed=aligned,matched_absolute=absolute,assignment=P,margins=margins)
    return row, arrays


def check_orthogonal(a):
    k = a.shape[-1]
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite rotation")
    error = float(np.linalg.norm(a@a.swapaxes(-1,-2)-np.eye(k),axis=(-2,-1)).max())
    if error>=1e-8:
        raise ValueError(f"Non-orthogonal R: {error}")
    return error


def assess(t,v,r,sup,limit,random):
    stat, mats = summarize_match(matched(t,v@r.T),sup,limit)
    stat["orth_error"] = check_orthogonal(r)
    stat["random_Q_percentile"] = float(np.mean(random<=stat["Q"]))
    mats["R"] = r
    return stat,mats


def historical(model, seed):
    path = BASELINE_ROOT/"DMG03"/"blind"/model/"s9_2__trial__glm3__i31_s31.npz"
    if not path.is_file():
        return None
    lock = json_read(BASELINE_ROOT/"DMG03/locks/blind_lock.json")["files"]
    if sha(path) != lock[str(path.relative_to(BASELINE_ROOT))]:
        raise ValueError("Historical Lab14 fixed baseline failed lock verification")
    with np.load(path,allow_pickle=False) as data:
        matches = np.flatnonzero(data["ids"]==BASELINE)
        if len(matches)!=1:
            raise ValueError("Historical baseline must select one fixed ID")
        i = matches[0]
        val = data["f_D"][i]
        j = int(np.nanargmin(val)) if np.isfinite(val).any() else 0
        return data["R"][i,0], data["R"][i,j]


def coverage(rows, registry):
    kinds = sorted({(r["measure"],r["frame"],r["metric"],r["stage"]) for r in rows})
    out = []
    for measure,frame,metric,stage in kinds:
        matched_rows = [r for r in rows if (r["measure"],r["frame"],r["metric"],r["stage"]) ==
                        (measure,frame,metric,stage)]
        for panel, expected in (("all",len(PANEL)),("L",15)):
            sample = [r for r in matched_rows if panel=="all" or r["model"].endswith("L")]
            valid = [r for r in sample if r["status"]=="ok"]
            values = dict(measure=measure,frame=frame,metric=metric,stage=stage,panel=panel,
                          denominator=expected,valid=len(valid),practical=sum(r["practical"] for r in valid),
                          strict=sum(r["strict"] for r in valid), weakest70=sum(r["weakest70"] for r in valid),
                          mcc90=sum(r["mcc90"] for r in valid),components=registry.get(metric,9))
            if valid:
                for name in ("MCC","MCC_min","margin_min","margin_mean","leak_RMS","Q","Q_min"):
                    a = np.array([r[name] for r in valid])
                    values.update({f"mean_{name}":float(a.mean()), f"median_{name}":float(np.median(a)),
                                   f"min_{name}":float(a.min())})
                values["panel_mean_MCC_ge90"] = bool(len(valid)==expected and values["mean_MCC"]>=.90)
            out.append(values)
    def rank(r):
        complete = r["valid"]==r["denominator"]
        return (r["measure"],r["stage"],r["panel"],-r["practical"],
                -r.get("min_margin_min",-np.inf) if complete else np.inf,
                -r.get("min_MCC_min",-np.inf) if complete else np.inf,
                -r.get("mean_margin_mean",-np.inf) if complete else np.inf,
                r["components"],r["metric"],r["frame"])
    return sorted(out,key=rank)


def evaluate(run):
    seal = unseal(run)
    cfg = json_read(run/"manifest/config.json")
    rows, contrasts, stability, random_rows, baseline, support = [], [], [], [], [], []
    test_hashes, packed, rotations, worst = {}, {}, {}, {}
    for model in cfg["models"]:
        job = run/"jobs"/model
        values = json_read(job/"blind.json")
        data, test_hashes[model] = evaluation_data(cfg,model)
        bump = {"model":model, "seed":cfg["seed"]}
        limit = .2 if model.removesuffix("L") in STRICT_20 else .3
        baseline_model = historical(model,cfg["seed"]) if cfg["wave"]=="POH01" and "s9_2" in data else None
        support.extend(dict(**bump,**r) for r in json_read(job/"support.json")["data"])
        with np.load(job/"rotations.npz",allow_pickle=False) as saved, np.load(job/"cache.npz",allow_pickle=False) as cache:
            for name in saved.files:
                if name.endswith(("|train","|val_d","|finalists")):
                    worst[name.split("|",1)[0]] = max(worst.get(name.split("|",1)[0],0.),check_orthogonal(saved[name]))
            for frame,(t,v,sup,star,scale) in data.items():
                k = len(star)
                unit = [(summarize_match(matched(t,v@r.T),sup["MCC"],limit)[0])
                        for r in haar(k,512,np.random.default_rng([18,31,k]))]
                random = np.array([u["Q"] for u in unit])
                identity, heat = assess(t,v,np.eye(k),sup["MCC"],limit,random)
                random_rows.append(dict(**bump,frame=frame,n=512,strict=np.mean([u["strict"] for u in unit]),
                                        practical=np.mean([u["practical"] for u in unit]),Q_p50=np.median(random),
                                        Q_p95=np.quantile(random,.95),**{f"identity_{a}":b for a,b in identity.items()}))
                if baseline_model is not None and frame=="s9_2":
                    for stage, r in zip(("train","val_d"), baseline_model):
                        ref, mats = assess(t,v,r,sup["MCC"],limit,random)
                        baseline.append(dict(**bump, historical_seed=31, model_spec="trial|glm3",frame=frame,
                                             metric=BASELINE,stage=stage,**ref))
                        packed.update({f"{model}|{frame}|Lab14|{stage}|{name}":val for name,val in mats.items()})
                for cand in values["rows"]:
                    if cand["frame"]!=frame:
                        continue
                    measure, metric = cand["measure"],cand["metric"]
                    tag = f"{frame}|{measure}|{metric}"
                    for stage in ("train","val_d"):
                        key = tag+"|"+stage
                        if key not in saved:
                            rows.append(dict(bump | cand | dict(stage=stage, status=("no_validation_result" if cand["status"]=="ok" else cand["status"]), strict=False, practical=False)))
                            continue
                        stat,mats = assess(t,v,saved[key],sup["MCC"],limit,random)
                        H = cache[f"{stage}|{measure}|UU"]
                        d = np.kron(scale,scale)
                        E = batch_uu(saved[key][None], H * np.outer(d,d)[None])[0]
                        self_energy = float(np.trace(E))
                        total_energy = float(E.sum())
                        mixed = max(total_energy-self_energy,0.)
                        rows.append(dict(**bump,**cand,stage=stage,**stat,UU_diag_energy=self_energy,
                                         UU_mixed_energy=mixed,UU_mixed_share=mixed/max(total_energy,1e-300)))
                        packed.update({f"{model}|{key}|{n}":v for n,v in mats.items()})
                        rotations[f"{model}|{key}"] = saved[key]
        contrasts.extend(dict(**bump,**r) for r in values["contrasts"])
        stability.extend(dict(**bump,**r) for r in values["large_check"])
    row_dict = {(r["model"],r["frame"],r["measure"],r["metric"],r["stage"]): r for r in rows}
    for r in contrasts:
        for stage in ("train","val_d"):
            pair = [row_dict.get((r["model"],r["frame"],m,r["metric"],stage),{}) for m in ("paired","cartesian")]
            if all(x.get("status")=="ok" and "MCC" in x for x in pair):
                for key in ("MCC","leak_max","margin_min","practical","strict"):
                    r[f"{stage}_paired_minus_cartesian_{key}"] = float(pair[0][key])-float(pair[1][key])
    result = run/"results"
    registry = {r["metric"]:int(r["components"]) for r in read_csv(run/"registry/candidate_registry.csv")}
    write_csv(result/"per_model_recovery.csv",rows)
    write_csv(result/"fixed_coverage.csv",coverage(rows,registry))
    write_csv(result/"paired_vs_cartesian.csv",contrasts)
    write_csv(result/"large_panel_stability.csv",stability)
    write_csv(result/"random_baseline.csv",random_rows)
    write_csv(result/"support_and_energy.csv",support)
    if baseline:
        write_csv(result/"lab14_locked_baseline.csv",baseline)
    write_csv(result/"failure_diagnostics.csv",
              (dict(r,failure=("flat_or_unavailable" if "MCC" not in r else
                               "+".join(k for k,v in [("MCC",r["MCC"]<.8),("leak",r["leak_max"]>.4),
                                                      ("margin",r["margin_min"]<=0)] if v)))
               for r in rows if not r["practical"]))
    write_npz(result/"all_recovery_correlations.npz",**packed)
    write_npz(result/"all_rotations.npz",**rotations)
    write_json(result/"evaluation_manifest.json",dict(locked_files=len(seal),test_sha256=test_hashes,
              rotation_max_error=worst, evaluated_models=len(cfg["models"]), valid_rotations=len(rotations),
              lab14_baseline_lock_sha256=sha(BASELINE_ROOT/"DMG03/locks/blind_lock.json") if baseline else None,
              python=sys.version, runtime={p:version(p) for p in ("numpy","scipy","torch","matplotlib")},
              recovery_rows=len(rows), blind_lock_sha256=sha(run/"locks/blind_lock.json")))
    print(run.name,"evaluated",len(cfg["models"]),"models and",len(rows),"rows",flush=True)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
