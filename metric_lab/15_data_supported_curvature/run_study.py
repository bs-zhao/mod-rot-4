"""Isolated execution and lock-first reporting for DSC-B/C/D/E/F."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

from dsc.common import LAB, PANEL, DEFAULT_OUT, FRAMES, json_save, load_json, locations, sha, npz_save
from dsc.report import csv_save, append_file, pack, refresh
from run_all import mutex, verified_lock, check_files


def run(args):
    wave = {"mixed": "M", "z-consensus": "Z"}.get(args.variant, args.wave[-1])
    if args.variant == "z-consensus" and args.wave != "DSC-F":
        raise ValueError("z-consensus is a DSC-F variant")
    if args.variant == "mixed" and args.wave != "DSC-C":
        raise ValueError("mixed is a DSC-C estimand variant")
    output = args.output_root.resolve()
    root = output / args.run_id
    root.mkdir(parents=True, exist_ok=True)
    with mutex(root):
        from dsc.study_worker import valid_configs
        sources = load_json(output / "frozen_inputs" / "source_manifest.json")
        mpath, rpath = root / "manifest/run.json", root / "registry/registry.json"
        source_root = Path(sources["source_root"])
        frames = FRAMES if wave == "B" else (args.frame,)
        plan = LAB / "configs" / f"{args.run_id}.md"
        configs = [f"{m}__{v}" for m, v in valid_configs(wave)]
        code = {p.relative_to(LAB).as_posix(): sha(p) for p in sorted((LAB / "dsc").rglob("*.py"))}
        code["run_study.py"] = sha(LAB / "run_study.py")
        jobs = [(m, f) for m in PANEL for f in frames]
        expected = {f"{m}_{f}": (m, f) for m, f in jobs}
        info = dict(wave=wave, source_root=str(source_root), plan_sha=sha(plan), code=code,
                    frames=frames, workers=args.jobs, expected_jobs=list(expected), parent=args.parent)
        if (root / "locks/candidate_lock.json").exists():
            raise FileExistsError("Archived runs are immutable")
        if mpath.exists() and load_json(mpath) != {**info, "frames": list(frames)}:
            raise ValueError("Resume config/source code differs")
        json_save(mpath, info)
        json_save(rpath, dict(configs=configs))
        (root / "hypothesis.md").write_bytes(plan.read_bytes())
        for key in ("logs", "results", "cache", "locks", "eval", "jobs"):
            (root / key).mkdir(exist_ok=True)
        states_file = root / "manifest/jobs.json"
        states = load_json(states_file) if states_file.exists() else {}
        for k, result in states.items():
            if result["status"] == "ok":
                check_files(root, result)
        parent = verified_lock(output / args.parent) if wave in {"F", "Z"} else None

        def one(pair):
            model, frame = pair
            key = f"{model}_{frame}"
            a = perf_counter()
            sub = root / "jobs" / key
            if sub.exists():
                sub.rename(sub.with_name(sub.name + "_incomplete_" + str(os.getpid())))
            payload = output / "frozen_inputs" / "direct" / f"{model}.npz"
            source = sources["models"][model]
            digest = source["direct_sha"]
            options = []
            if wave in "CDEM":
                frozen = output / "frozen_inputs" / "frozen_decoder" / (model + ".pt")
                if not frozen.exists():
                    with (root / "logs" / f"{key}_prepare.log").open("w") as log:
                        prepare = subprocess.run([sys.executable, "-B", "-m", "dsc.stage_f",
                             str(locations(source_root, model)[0]), source["source_sha"], source["checkpoint_sha"], str(frozen)],
                             cwd=LAB, stdout=log, stderr=subprocess.STDOUT)
                    if prepare.returncode != 0:
                        return dict(job=key, model=model, frame=frame, status="decoder_prepare_error")
                options += ["--frozen", str(frozen), "--read-only-root", str(source_root)]
            if wave == "Z":
                options += ["--geometry-payload", str(payload), "--geometry-sha", digest]
            if parent is not None:
                inheritance = parent["included"].get(f"{model}_{frame}_31_31")
                if inheritance is None:
                    return dict(job=key, model=model, frame=frame, status="missing_parent")
                folder = output / args.parent / "jobs" / inheritance["job"]
                payload = folder / "rotations_and_moments.npz"
                digest = inheritance["files"][payload.name]
                options += ["--parent-blind", str(folder / "blind.json")]
            cmd = [sys.executable, "-B", "-m", "dsc.study_worker", "--wave", wave,
                   "--input", str(payload), "--sha", digest, "--output", str(sub),
                   "--frame", frame, "--anchors", str(32 if wave == "B" else 16), *options]
            with (root / "logs" / f"{key}.log").open("w") as log:
                log.write(subprocess.list2cmdline(cmd) + "\n")
                log.flush()
                process = subprocess.run(cmd, cwd=LAB, stdout=log, stderr=subprocess.STDOUT)
            result = dict(job=key, model=model, frame=frame, exit_code=process.returncode,
                          status="ok" if process.returncode == 0 else "error", seconds=perf_counter() - a, input_sha=digest)
            if not process.returncode:
                result["files"] = {p.name: sha(p) for p in sub.iterdir() if p.is_file()}
            print(args.run_id, key, result["status"], round(result["seconds"], 2), flush=True)
            return result

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for value in pool.map(one, [pair for key, pair in expected.items() if key not in states]):
                states[value["job"]] = value
                json_save(states_file, states)
        included = {key: job for key, job in states.items() if job["status"] == "ok"}
        lock = dict(included=included, excluded=sorted(set(expected) - set(included)),
                    registry_sha=sha(rpath), manifest_sha=sha(mpath))
        if wave == "A":
            vals = {}
            for key in included:
                for row in load_json(root / "jobs" / key / "blind.json")["candidates"]:
                    if "val_a_gain" in row:
                        vals.setdefault(row["config"], []).append(row["val_a_gain"])
            scores = [(sum(v) / len(v), k) for k, v in vals.items() if len(v) == len(PANEL)]
            lock["val_a_selection"] = sorted(scores, key=lambda score: (-score[0], score[1]))[0] if scores else None
        lock_path = root / "locks/candidate_lock.json"
        json_save(lock_path, lock)
        lock_path.with_suffix(".sha256").write_text(sha(lock_path) + "\n", encoding="ascii")
        verified_lock(root)
        from dsc.eval_only.recovery import evaluate_one
        rows, metadata, id_rows = [], [], []
        for key, job in states.items():
            model, frame = job["model"], job["frame"]
            lookup, statuses = {}, {}
            if key in included:
                sub = root / "jobs" / key
                blind = load_json(sub / "blind.json")
                metadata.extend(dict(model=model, frame=frame, **row) for row in blind["observations"])
                statuses = {r["config"]: r["status"] for r in blind["candidates"]}
                id_rows.extend(dict(model=model, frame=frame, **r) for r in blind["candidates"])
                if configs:
                    try:
                        report, ut, truth_sha = evaluate_one(model, frame, source_root,
                                                            sources["models"][model], sub / "rotations_and_moments.npz")
                        npz_save(root / "eval" / f"{key}_UT.npz", compress=True, **ut)
                        lookup = {(row["config"], row["mode"]): dict(truth_sha=truth_sha, **row) for row in report}
                    except (OSError, KeyError, ValueError) as err:
                        statuses = {cfg: f"evaluation_error: {err}" for cfg in configs}
            for cfg in configs:
                for mode in ("train", "validation_d"):
                    row = lookup.get((cfg, mode), dict(config=cfg, mode=mode, status=("no_independent_deployment" if statuses.get(cfg) == "ok" else statuses.get(cfg, job["status"])),
                                                       passed=False))
                    rows.append(dict(model=model, frame=frame, **row))
        results = root / "results"
        csv_save(results / "job_status.csv", list(states.values()))
        csv_save(results / "blind_recovery.csv", rows)
        csv_save(results / "identifiability.csv", id_rows)
        csv_save(results / dict(A="weak_moment_diagnostics.csv", B="support_coverage.csv", C="scale_diagnostics.csv", D="proxy_pareto.csv",
                                E="geometry_rank.csv", F="moment_inheritance.csv", M="mixed_derivative_diagnostics.csv", Z="latent_constraint_diagnostics.csv")[wave], metadata)
        diversity = []
        for frame in frames:
            for cfg in configs:
                for mode in ("train", "validation_d"):
                    data = [r for r in rows if (r["frame"], r["config"], r["mode"]) == (frame, cfg, mode)]
                    diversity.append(dict(frame=frame, mode=mode, config=cfg, passed=sum(r["passed"] for r in data),
                                          valid=sum("MCC" in r for r in data), denominator=len(PANEL)))
        diversity.sort(key=lambda d: (-d["passed"], d["config"]))
        csv_save(results / "fixed_coverage.csv", diversity)
        csv_save(results / "large_array_index.csv", [dict(path=p.relative_to(root).as_posix(), sha=sha(p), bytes=p.stat().st_size)
                  for p in sorted(root.rglob("*.npz"))])
        archive = pack(output, root, sorted(f for f in root.rglob("*") if f.is_file()
                       and f.suffix in {".json", ".csv", ".md", ".log"}))
        line = dict(run_id=root.name, wave=args.wave, stage="all 30", expected_jobs=len(expected),
                    completed_jobs=len(included), panel_size=30, best=[r for r in diversity if r["mode"] == "train"][:3],
                    best_deploy=[r for r in diversity if r["mode"] == "validation_d"][:3],
                    archive=archive.name, archive_sha=sha(archive), selected=lock.get("val_a_selection"))
        append_file(output / "wave_index.jsonl", __import__("json").dumps(line) + "\n")
        compact = LAB / "reports" / root.name
        for a in ("fixed_coverage.csv", "job_status.csv"):
            compact.mkdir(parents=True, exist_ok=True)
            (compact / a).write_bytes((results / a).read_bytes())
        json_save(compact / "wave_summary.json", line)
        refresh(output, line)
        print(line, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wave", required=True, choices=[f"DSC-{c}" for c in "ABCDEF"])
    p.add_argument("--run-id", required=True)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--frame", choices=FRAMES, default="s9")
    p.add_argument("--variant", choices=("default", "mixed", "z-consensus"), default="default")
    p.add_argument("--parent", default="DSCA02")
    p.add_argument("--jobs", choices=(1, 2), type=int, default=2)
    run(p.parse_args())
