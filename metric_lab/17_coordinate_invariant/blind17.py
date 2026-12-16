"""Independent blind workers for CI-B/E and CI-C, with sealed recovery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from common17 import (
    FRAMES, LAB, LAB15, OUT, PANEL, csv_save, json_save, load_json, np, npz_save, ok,
    sha, summarize_archive, truth_inputs,
)
from dsc.firewall import guard
from dsc.io import Observations
from dsc.search import library, plane, search


def candidates(k, search_seed=31):
    if k == 2:
        return plane(np.eye(2), 0, 1, np.linspace(0, np.pi/2, 361))
    return library(k, 64 if k <= 4 else 128, search_seed, "P1")


def split_draws(x, budget, seed=31):
    rng = np.random.default_rng([17, seed])
    return tuple(rng.permutation(s)[:min(len(s), n)] for s, n in zip(x, budget))


def choose_rotation(train, a, d, probes, k):
    info, final = search(train, probes, 2 if k <= 4 else 3, "P1")
    if final is None:
        return info, {}
    sample = a(probes)
    span = float(np.ptp(sample))
    train_r = final[info["best"]]
    if np.isfinite(sample).all() and span > 1e-10:
        info["val_a_blind_gain"] = float((np.median(sample) - a(train_r[None])[0]) / span)
    test = d(final)
    matrices = {"R": train_r, "finalists": final}
    if np.isfinite(test).all():
        j = int(np.argmin(test))
        matrices["DEP"] = final[j]
        info["val_d_best"] = j
    if np.max(np.linalg.norm(final @ final.swapaxes(-1, -2) - np.eye(k), axis=(-2,-1))) >= 1e-8:
        raise ValueError("Nonorthogonal blind finalist")
    return info, matrices


def behavior(path, digest, frozen, seed=31):
    from dsc.frozen_decoder import FrozenDecoder
    from behavior17 import behavioral_scores, convert, sample
    obs = Observations.load(path, digest, "s9")
    usage = split_draws((obs.train, obs.val_a, obs.val_d), (192, 192, 192), seed)
    decoder = FrozenDecoder(frozen, "s9")
    sampled = [sample(obs, ids, decoder, seed) for ids in usage]
    scale = np.load(path, allow_pickle=False)
    with scale as loaded:
        scaler = loaded["scale"]
    result, raw, stats = {}, {}, []
    for frame in FRAMES:
        sch = sampled if frame == "s9" else [convert(part, scaler) for part in sampled]
        result[frame] = []
        for label, (fields, eta, v) in zip(("train", "val_a", "val_d"), sch):
            losses, grams, details = behavioral_scores((fields, eta, v, not decoder.continuous))
            result[frame].append(losses)
            for metric, blocks in grams.items():
                for name, block in zip(("G", "UU", "UX"), blocks):
                    raw[f"{frame}|{label}|{metric}|{name}"] = block
            stats.append(dict(frame=frame, split=label, subjects=len(v), trials=eta.size, **details))
    return result, obs.v.shape[1], raw, stats


def distribution(path, digest, seed=31):
    from distribution17 import scores
    if sha(path) != digest:
        raise ValueError("Frozen blind data hash changed")
    with np.load(path, allow_pickle=False) as f:
        raw = f["z"]
        frames = raw, (raw - f["center"]) / f["scale"]
        usage = split_draws((f["train"], f["val_a"], f["val_d"]), (1024, 512, 512), seed)
    result = {}
    for frame, values in zip(FRAMES, frames):
        result[frame] = [scores(values[ids]) for ids in usage]
    return result, raw.shape[-1], {}, [dict(train=len(usage[0]), val_a=len(usage[1]), val_d=len(usage[2]))]


def worker(args):
    job = args.jobdir.resolve()
    if args.frozen is None:
        guard([args.payload], job, [Path(sys.base_prefix), LAB, Path(np.__file__).parents[1]])
        result, k, cool, tracks = distribution(args.payload, args.digest, args.seed)
    else:
        import torch
        frozen = args.frozen.resolve()
        payload = args.payload.resolve()
        blocked = {"eval_only", "oracle_inputs", "oracle_search", "replay", "bridge_diagnostics",
                   "postlock_diagnostics", "train_oracle_replay.csv"}
        def reject(event, inputs):
            if event != "open" or not isinstance(inputs[0], (str, bytes, os.PathLike)):
                return
            p = Path(os.fsdecode(inputs[0])).resolve()
            if p in {frozen, payload} or p.is_relative_to(job):
                return
            if {x.lower() for x in p.parts} & blocked:
                raise PermissionError(f"Oracle file denied: {p}")
        sys.addaudithook(reject)
        result, k, cool, tracks = behavior(payload, args.digest, frozen, args.seed)
    probes = candidates(k, args.search_seed)
    arrays, stats = {}, []
    for frame, (t, a, d) in result.items():
        for metric in args.methods or tuple(t):
            row, found = choose_rotation(t[metric], a[metric], d[metric], probes, k)
            tag = f"{frame}|{metric}"
            arrays.update({tag + "|" + key: v for key, v in found.items()})
            stats.append(dict(frame=frame, config=metric, **row))
    npz_save(job / "rotations.npz", compress=True, **arrays)
    if cool:
        npz_save(job / "moments.npz", compress=True, **cool)
    json_save(job / "blind.json", dict(results=stats, tracks=tracks))


def lock_stage(root, statuses):
    pool = {}
    included = {m: job for m, job in statuses.items() if job["status"] == "ok"}
    for model, job in included.items():
        blind = load_json(root / "jobs" / model / "blind.json")
        for item in blind["results"]:
            if "val_a_blind_gain" in item:
                pool.setdefault((item["frame"], item["config"]), []).append(item["val_a_blind_gain"])
    rank = sorted(((sum(obs) / len(obs), frame, cfg) for (frame, cfg), obs in pool.items()
                   if len(obs) == 30), key=lambda s: (-s[0], s[1], s[2]))
    blob = dict(jobs=included, excluded=sorted(set(PANEL) - set(included)), expected_models=list(PANEL),
                manifest_sha=sha(root / "manifest.json"), val_a_selection=rank[0] if rank else None)
    lock = root / "candidate_lock.json"
    json_save(lock, blob)
    lock.with_suffix(".sha256").write_text(sha(lock) + "\n", encoding="ascii")
    return blob


def verify(root):
    f = root / "candidate_lock.json"
    if sha(f) != f.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError("Blind lock changed")
    lock = load_json(f)
    if lock["manifest_sha"] != sha(root / "manifest.json"):
        raise ValueError("Frozen blind manifest changed")
    for m, job in lock["jobs"].items():
        for f, h in job["hash"].items():
            if sha(root / "jobs" / m / f) != h:
                raise ValueError(f"Locked job changed: {m}/{f}")
    return lock


def evaluate(root, specs):
    lock = verify(root)
    recovery, final = [], {}
    for model in PANEL:
        rowset = {}
        if model in lock["jobs"]:
            cohort, limit = truth_inputs(model)
            te = cohort["test"]
            blind = root / "jobs" / model
            with np.load(blind / "rotations.npz", allow_pickle=False) as rot:
                for name in rot.files:
                    frame, cfg, mode = name.split("|")
                    if mode not in {"R", "DEP"}:
                        continue
                    r = rot[name]
                    if np.linalg.norm(r @ r.T - np.eye(len(r))) >= 1e-8:
                        raise ValueError("Bad blind rotation")
                    v = te["z"] if frame == "s9" else te["scaled"]
                    flag, measures = ok(te["T"], v, te[frame+"_star"], r, limit)
                    short = dict(model=model, frame=frame, config=cfg, mode=mode, status="evaluated",
                                 passed=flag, leak_threshold=limit, **measures)
                    rowset[(frame, cfg, mode)] = short
                    if mode == "DEP" and lock["val_a_selection"] and [frame, cfg] == lock["val_a_selection"][1:]:
                        final[model] = r
        for f in FRAMES:
            for method in specs:
                for mode in ("R", "DEP"):
                    recovery.append(rowset.get((f, method, mode), dict(model=model, frame=f, config=method,
                                          mode=mode, status="missing_candidate", passed=False)))
    csv_save(root / "recovery.csv", recovery)
    info = []
    for k in sorted({(r["frame"],r["config"],r["mode"]) for r in recovery}):
        r = [r for r in recovery if (r["frame"],r["config"],r["mode"]) == k]
        info.append(dict(frame=k[0], config=k[1], mode=k[2], denominator=30,
                         passed=sum(x["passed"] for x in r), valid=sum(x["status"]=="evaluated" for x in r),
                         selected=bool(lock["val_a_selection"] and list(k[:2]) == lock["val_a_selection"][1:])))
    info.sort(key=lambda x: (-x["passed"],x["frame"],x["config"],x["mode"]))
    csv_save(root / "coverage.csv", info)
    if final:
        npz_save(root / "val_a_choice_val_d_rotations.npz", compress=True, **final)
    summarize_archive(root.name, [p for p in root.rglob("*") if p.is_file()], [root / "coverage.csv", root / "job_status.csv"])


def execute(args):
    which = args.wave
    if which == "CI_C":
        from distribution17 import METHODS
    else:
        from behavior17 import METHODS
    if args.methods and not set(args.methods).issubset(METHODS):
        raise ValueError("Unregistered blind objective")
    METHODS = tuple(args.methods or METHODS)
    root = OUT / (args.run_id or which)
    root.mkdir(parents=True, exist_ok=False)
    data = load_json(LAB15 / "frozen_inputs/source_manifest.json")["models"]
    input_root = LAB15 / "frozen_inputs"
    config = dict(wave=which, methods=METHODS, frame=FRAMES, seed=args.seed, search_seed=args.search_seed, models=PANEL, python=sys.executable,
                  code={f.name: sha(f) for f in sorted(LAB.glob("*.py"))},
                  input_sha={m: data[m]["direct_sha"] for m in PANEL})
    json_save(root / "manifest.json", config)

    def one(model):
        job = root / "jobs" / model
        job.mkdir(parents=True)
        cmd = [sys.executable, "-B", __file__, "--jobdir", str(job),
               "--payload", str(input_root / "direct" / (model + ".npz")), "--digest", data[model]["direct_sha"],
               "--seed", str(args.seed), "--search-seed", str(args.search_seed), "--methods", *METHODS]
        if which != "CI_C":
            frozen = input_root / "frozen_decoder" / (model + ".pt")
            cmd += ["--frozen", str(frozen)]
        then = monotonic()
        with (job / "run.log").open("w", encoding="utf-8") as log:
            log.write(subprocess.list2cmdline(cmd) + "\n")
            log.flush()
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        status = dict(model=model, status="error" if r.returncode else "ok", exit=r.returncode,
                      seconds=monotonic() - then)
        if r.returncode == 0:
            status["hash"] = {p.name: sha(p) for p in job.iterdir()}
        print(root.name, model, status["status"], round(status["seconds"], 2), flush=True)
        return status
    status = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for r in ex.map(one, PANEL):
            status[r["model"]] = r
            json_save(root / "job_status.json", status)
    csv_save(root / "job_status.csv", list(status.values()))
    lock_stage(root, status)
    subprocess.run([sys.executable, "-B", __file__, "--evaluate", str(root)], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wave", choices=("CI_B_E", "CI_C"))
    p.add_argument("--run-id")
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--search-seed", type=int, default=31)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    p.add_argument("--jobdir", type=Path)
    p.add_argument("--payload", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--digest")
    p.add_argument("--evaluate", type=Path)
    args = p.parse_args()
    if args.jobdir:
        worker(args)
    elif args.evaluate:
        evaluate(args.evaluate, load_json(args.evaluate / "manifest.json")["methods"])
    else:
        execute(args)


if __name__ == "__main__":
    main()
