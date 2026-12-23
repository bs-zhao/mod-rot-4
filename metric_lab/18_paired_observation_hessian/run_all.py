"""Run, seal, evaluate or resume one bounded Lab 18-P wave."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from audit import acceptance
from common import (DATA, FROZEN, FRAMES, L14, LAB, MEASURES, OUT, PANEL, ROOT, freeze, json_read, np,
                    sha, write_csv, write_json)
from metrics_adapter import IDS, registry
from selection_poh import shortlist


def execute(run, models, jobs, resume):
    manifest = run / "manifest/config.json"
    files = ("rotations.npz", "blind.json", "cache.npz", "sampled_rows.npz", "support.json")
    def one(model):
        out = run / "jobs" / model
        out.mkdir(parents=True, exist_ok=True)
        marker = out / "done.json"
        if marker.exists():
            if not resume:
                raise FileExistsError(f"{marker}: use --resume")
            row = json_read(marker)
            if row["config_sha"] != sha(manifest) or any(sha(out/f)!=h for f,h in row["files"].items()):
                raise ValueError(f"Existing blind job changed: {model}")
            return row
        n = len(list(out.glob("run_*.log"))) + 1
        start = perf_counter()
        if (out / "cache.npz").exists() and not resume:
            raise FileExistsError(f"Partial job {model}: use --resume")
        with (out / f"run_{n}.log").open("w", encoding="utf-8") as log:
            status = subprocess.run([sys.executable, "-B", str(LAB/"run.py"), str(manifest), model, str(out)],
                                    stdout=log, stderr=subprocess.STDOUT).returncode
        row = dict(model=model, status="ok" if status==0 else "error", exit=status,
                   seconds=perf_counter()-start, config_sha=sha(manifest))
        if status==0:
            row["files"] = {f:sha(out/f) for f in files}
            write_json(marker, row)
        print(run.name, model, row["status"], round(row["seconds"],1), flush=True)
        return row
    status = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for future in as_completed([pool.submit(one,m) for m in models]):
            row = future.result()
            status[row["model"]] = row
            write_csv(run/"results/job_status.csv", [{k:v for k,v in s.items() if k!="files"} for s in status.values()])
    if any(r["status"]!="ok" for r in status.values()):
        raise RuntimeError("Blind jobs failed. Inspect per-model logs and use --resume.")


def lock(run):
    cfg = json_read(run/"manifest/config.json")
    references = [
        ROOT/"metric_lab/12_functional_structure/structure_cache.py",
        ROOT/"metric_lab/12_functional_structure/structure_metrics.py",
        ROOT/"metric_lab/03_s9_metric_curves/s9curves/metrics152.py",
        ROOT/"metric_lab/07_unified_benchmark/wave4_2/measures.py",
        ROOT/"metric_lab/08_wave4_2_second_wave/wave2/optimizers.py",
        ROOT/"metric_lab/08_wave4_2_second_wave/wave2/evaluate_recovery.py",
        L14/"metric_lab/14_direct_matrix_rotation/directrot/metrics.py",
        L14/"metric_lab/14_direct_matrix_rotation/directrot/latent_distribution.py",
    ]
    write_json(run/"manifest/reference_code.json", {str(p):sha(p) for p in references})
    inputs = [*run.glob("manifest/*"), *run.glob("registry/*")]
    blind = []
    for m in cfg["models"]:
        job = run/"jobs"/m
        marker = job/"done.json"
        row = json_read(marker)
        for f,h in row["files"].items():
            if sha(job/f) != h:
                raise ValueError(f"Blind output changed before lock: {m}/{f}")
        blind += [marker, *(job / f for f in row["files"])]
    rank = {}
    for m in cfg["models"]:
        for r in json_read(run/"jobs"/m/"blind.json")["rows"]:
            if r.get("val_a_gain") is not None:
                key = (r["measure"],r["frame"],r["metric"])
                rank.setdefault(key, []).append(r["val_a_gain"])
    ranked = [dict(measure=p, frame=f, metric=m, mean_VAL_A_gain=float(np.mean(v)), valid=len(v))
              for (p,f,m),v in rank.items()]
    ranked.sort(key=lambda r:(-r["valid"],-r["mean_VAL_A_gain"],r["metric"],r["frame"]))
    write_csv(run/"results/val_a_blind_rank.csv",ranked)
    freeze(run, inputs+blind+[run/"results/val_a_blind_rank.csv"])
    print(run.name,"locked",len(cfg["models"]),"models",flush=True)


def declare(args, run, seed, seeds):
    phase = args.phase
    frozen = json_read(args.output_root/"POH00/manifest/source_manifest.json")
    sources = {m:frozen["models"][m] for m in (args.model or PANEL)}
    candidates = shortlist(args.output_root/args.shortlist_from) if args.shortlist_from else [
        (metric,frame) for frame in args.frames for metric in IDS]
    cfg = dict(wave="POH02" if args.shortlist_from else "POH01", models=list(sources),
               sources=sources, source_root=str(args.source_root), frozen_root=str(args.frozen_root),
               seed=seed, seeds=seeds, frames=args.frames, measures=args.measures, device=args.device,
               subjects=args.subjects, trials=args.trials, chunk=args.chunk, candidates=[list(x) for x in candidates],
               parent_lock=sha(args.output_root/args.shortlist_from/"locks/blind_lock.json") if args.shortlist_from else None,
               implementation={path.relative_to(LAB).as_posix(): sha(path) for path in sorted(LAB.glob("*.py"))
                               if path.name in {"audit.py","common.py","metrics_adapter.py","paired_cache.py","run.py","search_poh.py"}})
    manifest = run/"manifest/config.json"
    if manifest.exists():
        previous = json_read(manifest)
        if phase in {"all", "blind"} and previous != cfg:
            repair = run / "manifest/implementation_recovery.json"
            if not (args.resume and repair.exists() and
                    {k:v for k,v in previous.items() if k!="implementation"} ==
                    {k:v for k,v in cfg.items() if k!="implementation"} and
                    json_read(repair)["after"] == cfg["implementation"]):
                raise ValueError("Resume settings or implementation changed")
        return
    write_json(manifest,cfg)
    write_csv(run/"manifest/expected_jobs.csv", (dict(model=m,seed=seed) for m in sources))
    write_csv(run/"registry/candidate_registry.csv",[dict(r, frame=f, measures="|".join(args.measures),
              selection="POH01 post-lock panel-wide" if args.shortlist_from else "prespecified")
              for r in registry() for m,f in candidates if m==r["metric"]])


def process(args, run, seed, seeds):
    run.mkdir(parents=True,exist_ok=True)
    handle=run/"active.lock"
    with handle.open("x",encoding="ascii") as fp:
        fp.write(str(os.getpid()))
    try:
        if args.phase=="acceptance":
            acceptance(run,args.source_root,args.frozen_root,args.model or PANEL,args.jobs,args.chunk)
        else:
            if args.phase in {"all","blind"}:
                declare(args,run,seed,seeds)
                execute(run,args.model or PANEL,args.jobs,args.resume)
            if args.phase in {"all","lock"}:
                lock(run)
            if args.phase in {"all","evaluate"}:
                subprocess.run([sys.executable,"-B",str(LAB/"evaluate.py"),str(run)],check=True)
            if args.phase in {"all","archive"}:
                subprocess.run([sys.executable,"-B",str(LAB/"report.py"),str(run)],check=True)
    finally:
        handle.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    p.add_argument("--phase",choices=("all","acceptance","blind","lock","evaluate","archive"),default="all")
    p.add_argument("--jobs",type=int,choices=(1,2),default=2)
    p.add_argument("--model",nargs="+",choices=PANEL)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--output-root",type=Path,default=OUT)
    p.add_argument("--source-root",type=Path,default=DATA)
    p.add_argument("--frozen-root",type=Path,default=FROZEN)
    p.add_argument("--shortlist-from")
    p.add_argument("--subjects",type=int,default=128)
    p.add_argument("--trials",type=int,default=32)
    p.add_argument("--measures",nargs="+",choices=MEASURES,default=list(MEASURES))
    p.add_argument("--frames",nargs="+",choices=FRAMES,default=list(FRAMES))
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.device=="cuda" and a.jobs!=1:
        p.error("GPU cache must be serial")
    seeds = a.seeds or [a.seed]
    if a.shortlist_from and any(s not in (73,101) for s in seeds):
        p.error("POH02 confirmation uses seeds 73 and 101")
    for seed in seeds:
        run=a.output_root/(a.run_id if len(seeds)==1 else f"{a.run_id}_s{seed}")
        process(a,run,seed,seeds)


if __name__ == "__main__":
    main()
