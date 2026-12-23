"""Run, lock, evaluate and publish individual DSC-A waves."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
from time import perf_counter

from dsc.common import DEFAULT_OUT, FRAMES, LAB, PANEL, json_save, load_json, sha
from dsc.registry import BUDGETS, RULES
from dsc.report import csv_save, summarize


@contextmanager
def mutex(run):
    lock = run / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.getpid()}\n")
        yield
    finally:
        lock.unlink()


def source_hashes():
    modules = ["common", "registry", "io", "prepare", "direct_worker", "firewall", "search"]
    paths = [LAB / "run_all.py", LAB / "dsc" / "report.py", LAB / "dsc" / "eval_only" / "recovery.py"]
    paths += [LAB / "dsc" / f"{m}.py" for m in modules]
    paths += sorted((LAB / "dsc" / "direct").glob("*.py"))
    return {p.relative_to(LAB).as_posix(): sha(p) for p in paths}


def start_job(run, job, source, stage):
    model, frame, seed, search_seed = job
    key = f"{model}_{frame}_{seed}_{search_seed}"
    folder = run / "jobs" / key
    folder.mkdir(parents=True, exist_ok=False)
    if source["status"] != "ok":
        return dict(job=key, model=model, frame=frame, seed=seed, search_seed=search_seed,
                    status="missing_source", error=source.get("error", "Frozen source state unavailable"))
    begin = perf_counter()
    payload = run.parent / "frozen_inputs" / "direct" / f"{model}.npz"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    with (run / "logs" / f"{key}.log").open("w", encoding="utf-8") as log:
        command = [sys.executable, "-B", "-m", "dsc.direct_worker", str(payload), source["direct_sha"],
                   str(folder), frame, stage, str(seed), str(search_seed)]
        log.write(subprocess.list2cmdline(command) + "\n")
        log.flush()
        child = subprocess.run(command, cwd=LAB, env=env, stdout=log, stderr=subprocess.STDOUT)
    ok = child.returncode == 0
    result = dict(job=key, model=model, frame=frame, seed=seed, search_seed=search_seed,
                  status="ok" if ok else "error", exit_code=child.returncode, seconds=perf_counter() - begin)
    if ok:
        result["files"] = {p.name: sha(p) for p in (folder / "blind.json", folder / "rotations_and_moments.npz")}
    print(key, result["status"], round(result["seconds"], 2), flush=True)
    return result


def check_files(run, job):
    for name, digest in job["files"].items():
        if sha(run / "jobs" / job["job"] / name) != digest:
            raise ValueError(f"Locked blind artifact changed: {job['job']}/{name}")


def create_lock(run, jobs, expected, registry):
    locked = {}
    val_a = {}
    for key, job in jobs.items():
        if job["status"] != "ok":
            continue
        check_files(run, job)
        locked[key] = job
        for row in load_json(run / "jobs" / key / "blind.json")["candidates"]:
            if "val_a_gain" in row:
                val_a.setdefault((job["frame"], row["config"]), []).append(row["val_a_gain"])
    panel = len(PANEL)
    viable = [(sum(gains) / len(gains), frame, config) for (frame, config), gains in val_a.items()
              if len(gains) == panel]
    chosen = None
    if viable:
        gain, frame, config = sorted(viable, key=lambda t: (-t[0], t[1], t[2]))[0]
        chosen = dict(frame=frame, config=config, mean_panel_val_a_gain=gain)
    lock = dict(included=locked, excluded=sorted(set(expected) - set(locked)),
                registry_sha=sha(registry), manifest_sha=sha(run / "manifest" / "run.json"),
                partial=len(locked) != len(expected), val_a_selection=chosen)
    path = run / "locks" / "candidate_lock.json"
    json_save(path, lock)
    (path.with_suffix(".sha256")).write_text(sha(path) + "\n", encoding="ascii")
    return lock


def verified_lock(run):
    path = run / "locks" / "candidate_lock.json"
    if sha(path) != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError("Candidate lock digest differs")
    lock = load_json(path)
    for filename, field in (("registry/registry.json", "registry_sha"), ("manifest/run.json", "manifest_sha")):
        if sha(run / filename) != lock[field]:
            raise ValueError(f"Locked {filename} differs")
    for job in lock["included"].values():
        check_files(run, job)
    return lock


def evaluate(run, manifest, lock, jobs):
    from dsc.common import npz_save
    from dsc.eval_only.recovery import evaluate_one
    readout, details = [], []
    for key, job in jobs.items():
        model, frame = job["model"], job["frame"]
        prefix = {k: job[k] for k in ("model", "frame", "seed", "search_seed")}
        recovery = {}
        if key in lock["included"]:
            artifacts = run / "jobs" / key
            blind = load_json(artifacts / "blind.json")
            for info in blind["diagnostics"]:
                details.append(dict(**prefix, track="D", channel=blind["channel"], **info))
            for row in blind["candidates"]:
                prefix_run = dict(**prefix, config=row["config"])
                recovery.update({(row["config"], mode): dict(**prefix_run, mode=mode, status=row["status"], passed=False)
                                 for mode in ("train", "validation_d")})
            try:
                rows, matrices, truth_sha = evaluate_one(model, frame, manifest["source_root"],
                        manifest["sources"][model], artifacts / "rotations_and_moments.npz")
                npz_save(run / "eval" / f"{key}_UT.npz", compress=True, **matrices)
                for row in rows:
                    recovery[row["config"], row["mode"]] = dict(**prefix, truth_sha=truth_sha, **row)
            except (OSError, ValueError, KeyError) as exc:
                for row in recovery.values():
                    row.update(status="evaluation_error", error=str(exc))
        for rule in RULES:
            config = "__".join(rule)
            for mode in ("train", "validation_d"):
                row = recovery.get((config, mode), dict(**prefix, config=config, mode=mode, status=job["status"], passed=False))
                readout.append(row)
    return readout, details


def validate_code(run, manifest, args):
    if manifest["code"] != source_hashes():
        raise ValueError("Run code SHA differs. Use a new run ID.")
    if manifest["wave"] != args.wave or manifest["stage"] != args.stage:
        raise ValueError("Requested wave or stage differs from frozen run manifest")


def run_wave(args):
    output = Path(args.output_root).resolve()
    run = output / args.run_id
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("Unsafe run ID")
    run.mkdir(parents=True, exist_ok=True)
    if not args.resume and (run / "manifest" / "run.json").exists() and args.phase in {"all", "blind"}:
        raise FileExistsError("Use --resume for an unfinished run, or a new run ID")
    with mutex(run):
        for sub in ("manifest", "jobs", "registry", "blind", "cache", "fits", "locks", "logs", "eval", "results", "figures", "archive"):
            (run / sub).mkdir(exist_ok=True)
        registry = run / "registry" / "registry.json"
        mpath = run / "manifest" / "run.json"
        ledger = run / "manifest" / "jobs.json"
        if mpath.exists():
            manifest = load_json(mpath)
            validate_code(run, manifest, args)
        else:
            if args.phase not in {"all", "blind"}:
                raise ValueError("Run manifest missing")
            source = load_json(output / "frozen_inputs" / "source_manifest.json")
            if args.source_root and Path(args.source_root).resolve() != Path(source["source_root"]):
                raise ValueError("Source differs from verified export")
            models = args.model or (("C1", "CR3", "A3", "A7", "C1L", "A3L") if args.wave == "DSC-00" else PANEL)
            frames = args.frame or FRAMES
            manifest = dict(wave=args.wave, stage=args.stage, budget=BUDGETS[args.stage], models=models,
                            frames=frames, seeds=args.seeds, search_seeds=args.search_seeds,
                            python=sys.executable, workers=args.jobs, source_root=source["source_root"],
                            sources={m: source["models"][m] for m in models}, code=source_hashes())
            prereg = LAB / "configs" / ("DSC00.md" if args.wave == "DSC-00" else f"{args.run_id}.md")
            if not prereg.is_file():
                raise FileNotFoundError(f"Preregistration missing: {prereg}")
            shutil.copyfile(prereg, run / "hypothesis.md")
            json_save(registry, dict(rules=RULES, same_basis_for_splits=True,
                                     nuisance="independent TRAIN split", recovery_thresholds="frozen"))
            json_save(mpath, manifest)
        expected = {}
        for m in manifest["models"]:
            for f in manifest["frames"]:
                for s in manifest["seeds"]:
                    for ss in manifest["search_seeds"]:
                        expected[f"{m}_{f}_{s}_{ss}"] = (m, f, s, ss)
        if not (run / "manifest" / "expected.json").exists():
            json_save(run / "manifest" / "expected.json", expected)
        if args.dry_run:
            print(manifest["wave"], len(expected), "jobs")
            return
        jobs = load_json(ledger) if ledger.exists() else {}
        if args.phase in {"blind", "all"} and not (run / "locks" / "candidate_lock.json").exists():
            pending = []
            for key, job in expected.items():
                if key in jobs:
                    if jobs[key]["status"] == "ok":
                        check_files(run, jobs[key])
                    continue
                orphan = run / "jobs" / key
                if orphan.exists():
                    orphan.rename(orphan.with_name(orphan.name + "_incomplete_" + str(os.getpid())))
                pending.append(job)
            def work(job):
                return start_job(run, job, manifest["sources"][job[0]], manifest["stage"])
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                for result in pool.map(work, pending):
                    jobs[result["job"]] = result
                    json_save(ledger, jobs)
            create_lock(run, jobs, expected, registry)
        lock = verified_lock(run)
        if args.phase in {"all", "evaluate", "archive"}:
            if args.wave == "DSC-00":
                details, ratings = [], []
                # A smoke job exercises I/O and numerical paths without seeing any recovery labels.
                for key, job in lock["included"].items():
                    for info in load_json(run / "jobs" / key / "blind.json")["diagnostics"]:
                        details.append(dict(model=job["model"], frame=job["frame"], **info))
                acceptance = LAB / "reports" / "DSC00" / "acceptance.csv"
                if acceptance.is_file():
                    shutil.copyfile(acceptance, run / "results" / "acceptance.csv")
            elif args.phase == "archive":
                raise ValueError("Archive with --phase evaluate to regenerate the post-lock tables")
            else:
                ratings, details = evaluate(run, manifest, lock, jobs)
            summarize(output, run, manifest, lock, ratings, details, expected)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wave", choices=("DSC-00", "DSC-A"), required=True)
    p.add_argument("--track", choices=("D",), default="D")
    p.add_argument("--run-id", required=True)
    p.add_argument("--phase", choices=("all", "blind", "evaluate", "archive"), default="all")
    p.add_argument("--stage", choices=tuple(BUDGETS))
    p.add_argument("--source-root")
    p.add_argument("--output-root", default=DEFAULT_OUT)
    p.add_argument("--model", nargs="+", choices=PANEL)
    p.add_argument("--frame", nargs="+", choices=FRAMES)
    p.add_argument("--seeds", nargs="+", type=int, default=[31])
    p.add_argument("--search-seeds", nargs="+", type=int, default=[31])
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.stage = args.stage or ("smoke" if args.wave == "DSC-00" else "P0")
    run_wave(args)


if __name__ == "__main__":
    main()
