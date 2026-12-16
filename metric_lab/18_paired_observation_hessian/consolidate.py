"""Cross-seed recovery and final fixed-rule deliverables."""
from pathlib import Path
import sys

from common import LAB, OUT, PANEL, archive, json_read, np, read_csv, sha, unseal, write_csv, write_json, write_npz


def sampled_subjects(run, model, split):
    path = run/"jobs"/model/"sampled_rows.npz"
    with np.load(path,allow_pickle=False) as f:
        p = set(f[f"{split}|paired|sid"])
        c = set(f[f"{split}|cartesian|sid"])
        if p != c:
            raise ValueError(f"Measure anchors differ: {run.name}/{model}/{split}")
        return p


def seed_result(root, name="POH02"):
    runs=[root/n for n in ("POH01R","POH02R_s73","POH02R_s101")]
    for run in runs:
        unseal(run)
    source = {r.name:sha(r/"locks/blind_lock.json") for r in runs}
    cfg=json_read(runs[-1]/"manifest/config.json")
    expected_candidates=cfg["candidates"]
    assert json_read(runs[1]/"manifest/config.json")["candidates"]==expected_candidates
    assert all(json_read(r/"manifest/config.json")["models"]==list(PANEL) for r in runs)
    out=root/name
    out.mkdir(exist_ok=True)
    overlap=[]
    for m in PANEL:
        for split in ("train","val_a","val_d"):
            cohorts = [sampled_subjects(r,m,split) for r in runs]
            shared=[len(cohorts[a]&cohorts[b]) for a,b in ((0,1),(0,2),(1,2))]
            assert shared==[0,0,0], (m,split,shared)
            overlap.append(dict(model=m,split=split,seed31=len(cohorts[0]),seed73=len(cohorts[1]),
                                seed101=len(cohorts[2]),overlap31_73=shared[0],overlap31_101=shared[1],
                                overlap73_101=shared[2]))
    rows, all_r, heat, packed = [], {}, {}, []
    for run in runs:
        seed=json_read(run/"manifest/config.json")["seed"]
        for a in read_csv(run/"results/per_model_recovery.csv"):
            if [a["metric"],a["frame"]] in expected_candidates:
                rows.append(a)
        for n, dest in (("all_rotations.npz", all_r),("all_recovery_correlations.npz", heat)):
            with np.load(run/"results"/n,allow_pickle=False) as f:
                for metric,frame in expected_candidates:
                    for m in PANEL:
                        for measure in ("paired","cartesian"):
                            prefix = f"{m}|{frame}|{measure}|{metric}|val_d"
                            labels = ("",) if dest is all_r else ("matched_signed","matched_absolute","signed","margins")
                            for label in labels:
                                key = prefix+"|"+label if label else prefix
                                if key in f:
                                    dest[f"{seed}|{key}"] = f[key]
    def valid(a):
        return bool(a.get("MCC")) and a["status"]=="ok"
    for metric,frame in expected_candidates:
        for measure in ("paired","cartesian"):
            views = [a for a in rows if (a["metric"],a["frame"],a["measure"],a["stage"])==
                     (metric,frame,measure,"val_d")]
            for panel in ("all","L"):
                sample = [a for a in views if panel=="all" or a["model"].endswith("L")]
                sets = {s:{a["model"] for a in sample if a["seed"]==s and a["practical"]=="True"}
                        for s in ("31","73","101")}
                strict={s:{a["model"] for a in sample if a["seed"]==s and a["strict"]=="True"}
                        for s in ("31","73","101")}
                minimum = lambda a,key: min((float(r[key]) for r in a),default=-1.)
                worst_seed=min(sets,key=lambda s:(len(sets[s]),minimum(
                    [a for a in sample if a["seed"]==s and valid(a)],"margin_min")))
                worst_rows=[a for a in sample if a["seed"]==worst_seed and valid(a)]
                good=[a for a in sample if valid(a)]
                packed.append(dict(metric=metric,frame=frame,measure=measure,panel=panel,
                                   denominator=30 if panel=="all" else 15,
                                   **{f"practical_{s}":len(v) for s,v in sets.items()},
                                   **{f"strict_{s}":len(v) for s,v in strict.items()},
                                   common_practical=len(set.intersection(*sets.values())),
                                   common_strict=len(set.intersection(*strict.values())),
                                   min_practical=min(map(len,sets.values())),worst_seed=worst_seed,
                                   worst_margin_min=minimum(good,"margin_min"),
                                   worst_MCC_min=minimum(good,"MCC_min"),
                                   mean_margin=float(np.mean([float(a["margin_mean"]) for a in good])) if good else -1.,
                                   worst_seed_mean_MCC=float(np.mean([float(a["MCC"]) for a in worst_rows])) if worst_rows else None,
                                   worst_seed_max_leak=max((float(a["leak_max"]) for a in worst_rows),default=None),
                                   worst_seed_min_margin=minimum(worst_rows,"margin_min") if worst_rows else None,
                                   missing=(90 if panel=="all" else 45)-len(good)))
    complexity={a["metric"]:int(a["components"]) for a in read_csv(runs[-1]/"registry/candidate_registry.csv")}
    def rank(a):
        return (a["measure"],a["panel"],-a["common_practical"],-a["min_practical"],a["missing"],
                -a["worst_margin_min"],-a["worst_MCC_min"],-a["mean_margin"],complexity[a["metric"]],a["metric"],a["frame"])
    packed.sort(key=rank)
    best = {panel: next(a for a in packed if a["panel"]==panel and a["measure"]=="paired") for panel in ("all","L")}
    final = {(v["metric"],v["frame"]) for v in best.values()}
    exports = {}
    for m in PANEL:
        for metric,frame in final:
            key=f"101|{m}|{frame}|paired|{metric}|val_d"
            if key in all_r:
                exports[f"{m}|{frame}|{metric}"]=all_r[key]
    write_npz(out/"results/final_rotations_seed101.npz",**exports)
    write_npz(out/"results/confirmed_rotations_all_seeds.npz",**all_r)
    write_npz(out/"results/confirmed_UT_all_seeds.npz",**heat)
    write_csv(out/"results/seed_robustness.csv", packed)
    write_csv(out/"results/subject_overlap.csv",overlap)
    write_csv(out/"results/per_model_confirmation.csv",rows)
    baseline = runs[0] / "results/lab14_locked_baseline.csv"
    if baseline.exists():
        (out/"results/lab14_locked_baseline.csv").write_bytes(baseline.read_bytes())
    write_json(out/"manifest/final_selection.json",dict(recommendation=best, default_export_seed=101,
               independent_test_panel=False, intersection_priority=True, source_blind_lock_sha=source))
    for run in runs:
        plots = out/"figures"/run.name
        plots.mkdir(parents=True,exist_ok=True)
        for f in (run/"figures").glob("*.png"):
            (plots/f.name).write_bytes(f.read_bytes())
    z=archive(out,[p for p in out.rglob("*") if p.is_file() and "archive" not in p.relative_to(out).parts])
    place=LAB/"reports"/name
    place.mkdir(parents=True,exist_ok=True)
    for f in (out/"results/seed_robustness.csv",out/"results/subject_overlap.csv",out/"manifest/final_selection.json"):
        (place/f.name).write_bytes(f.read_bytes())
    write_json(place/"archive.json",dict(file=z.name,sha256=sha(z),local_artifact=str(z)))
    (place / "final_rotations_seed101.npz").write_bytes((out/"results/final_rotations_seed101.npz").read_bytes())
    for i,(metric,frame) in enumerate(expected_candidates,1):
        if (metric,frame) in final:
            for f in (out/"figures"/"POH02R_s101").glob(f"{i:02d}_paired_UT_*.png"):
                (place/f.name).write_bytes(f.read_bytes())
    print(z, flush=True)
    return best


if __name__=="__main__":
    seed_result(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
