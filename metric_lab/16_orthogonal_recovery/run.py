"""Prepare, fit TRAIN-only supervised diagnostics, lock, then evaluate TEST."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

from orthogonal import Moments, circle_bound, readout, row_bound, witness

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[1]
sys.path.insert(0, str(REPO / "metric_lab" / "15_data_supported_curvature"))
from dsc.common import FRAMES, PANEL, json_save, load_json, locations, npz_save, sha
from dsc.eval_only.recovery import match
from dsc.firewall import guard
from dsc.report import csv_save, pack

OUT = REPO / "outputs" / "metric_lab" / LAB.name
SOURCE_CHECKOUT = Path("C:/Users/bings/.codex/worktrees/lab15-data-supported-curvature/mod-rot-4")
SOURCE_OUTPUT = SOURCE_CHECKOUT / "outputs/metric_lab/15_data_supported_curvature"


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    original = SOURCE_OUTPUT
    source_manifest = load_json(original / "frozen_inputs/source_manifest.json")
    source_root = Path(source_manifest["source_root"])
    archive = original / "archive/DSCA02_key.zip"
    expected = archive.with_suffix(".zip.sha256").read_text(encoding="ascii").split()[0]
    if sha(archive) != expected:
        raise ValueError("Historical P1 archive differs from its checksum")
    with ZipFile(archive) as f:
        verified = json.loads(f.read("zip_manifest.json"))
        report = f.read("results/blind_recovery.csv")
        from hashlib import sha256
        if sha256(report).hexdigest() != verified["results/blind_recovery.csv"]:
            raise ValueError("Historical P1 recovery digest differs")
    preexisting = {}
    for row in csv.DictReader(report.decode("utf-8").splitlines()):
        if row["truth_sha"]:
            preexisting.setdefault(row["model"], set()).add(row["truth_sha"])
    results = {}
    for model in PANEL:
        file, truth = locations(source_root, model)
        source_digest, truth_digest = sha(file), sha(truth)
        if source_digest != source_manifest["models"][model]["source_sha"] or preexisting[model] != {truth_digest}:
            raise ValueError(f"Frozen Lab 15 provenance mismatch for {model}")
        with np.load(file, allow_pickle=False) as f, np.load(truth, allow_pickle=False) as tr:
            z, t = f["z"], tr["T"]
            splits = {s: f[f"split_{s}"] for s in ("train", "validation", "test")}
            if not np.array_equal(splits["test"], tr["test"]):
                raise ValueError(f"TEST split mismatch for {model}")
            from hashlib import sha256
            for s, ids in splits.items():
                split_digest = sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
                if split_digest != source_manifest["models"][model]["split_sha"][s]:
                    raise ValueError(f"Split SHA mismatch for {model}, {s}")
            center, scale = tr["s9_2|z_mean"], tr["s9_2|z_std"]
            if not (np.allclose(z.mean(0), center, rtol=1e-8, atol=1e-10)
                    and np.allclose(z.std(0), scale, rtol=1e-8, atol=1e-10)):
                raise ValueError(f"Historical scaler mismatch for {model}")
            rv = (z - center) / scale
            data = dict(z=z, scaled=rv)
            for s, ids in splits.items():
                params = {k: arr[ids] for k, arr in data.items()}
                params.update(T=t[ids], subjects=ids)
                params.update({f"{n}_star": tr[f"{n}|R_star"] for n in FRAMES})
                npz_save(root / "oracle_inputs" / s / (model + ".npz"), **params)
        results[model] = dict(source_sha=source_digest, truth_sha=truth_digest,
                              inputs={s: sha(root / "oracle_inputs" / s / (model + ".npz")) for s in splits},
                              threshold=.2 if model.removesuffix("L") in {"C1", "C2", "C3", "A2", "A6", "A9"} else .3)
    json_save(root / "source_manifest.json", {"models": results, "p1_archive_sha256": expected,
                                            "protocol_sha": sha(LAB / "O01_PREREG.md"),
                                            "code_sha": {p.name: sha(p) for p in (LAB / "run.py", LAB / "orthogonal.py")}})


def get(root, model, split, manifest):
    path = root / "oracle_inputs" / split / (model + ".npz")
    if sha(path) != manifest["models"][model]["inputs"][split]:
        raise ValueError(f"Oracle export digest changed for {model}, {split}")
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def historical(t, v, rotation, mcc_target, leak):
    e, c, _, permutation = match(t, v @ rotation.T)
    orth = np.linalg.norm(rotation @ rotation.T - np.eye(len(rotation)))
    if orth >= 1e-8:
        raise ValueError("Nonorthogonal witness")
    stat = dict(mcc=e["MCC"], leakage=e["leak_max"], mcc_min=e["MCC_min"], mean_leak=e["leak_mean"],
                mcc_margin=e["MCC"] - mcc_target, real_leakage_margin=leak - e["leak_max"], orth_error=float(orth),
                passed=bool(e["MCC"] >= mcc_target and e["leak_max"] < leak))
    return stat, c, permutation


def solve_model(root, model, split, manifest):
    item = get(root, model, split, manifest)
    t = item["T"]
    leakage = manifest["models"][model]["threshold"]
    details, arrays = [], {}
    for frame in FRAMES:
        v = item["z"] if frame == "s9" else item["scaled"]
        star = item[frame + "_star"]
        m = Moments.from_data(t, v)
        baseline, base_corr, base_perm = historical(t, v, star, 0, leakage)
        target = baseline["mcc"] - .05
        r, trace = witness(m, star, target, leakage)
        rr, corr, perm = historical(t, v, r, target, leakage)
        bound, dual, bounds = row_bound(m.projected, leakage)
        cover_epsilon, cover_cells, angle_upper = None, None, None
        if len(r) == 2:
            angle_upper, cover_epsilon, cover_cells = circle_bound(m, leakage)
        upper = min(bound, angle_upper) if angle_upper is not None else bound
        if rr["passed"] and rr["mcc"] > upper + 1e-8:
            raise ValueError("Empirical witness contradicts relaxation")
        if rr["passed"]:
            status = "witness"
        elif upper < target:
            status = "excluded_by_upper_bound"
        else:
            status = "unresolved"
        details.append(dict(model=model, frame=frame, split=split, condition=m.condition, status=status,
                            target=target, threshold=leakage, rstar_mcc=baseline["mcc"],
                            rstar_leak=baseline["leakage"], row_upper=bound, circle_upper=angle_upper,
                            upper=upper, upper_margin=upper-target, circle_epsilon=cover_epsilon, circle_active=cover_cells,
                            starts=trace["starts"], library_size=trace["library_size"], **rr))
        arrays.update({f"{frame}_R": r, f"{frame}_corr": corr, f"{frame}_matching": perm,
                       f"{frame}_Rstar_corr": base_corr, f"{frame}_Rstar_matching": base_perm,
                       f"{frame}_dual": dual, f"{frame}_axis_bounds": np.asarray(bounds),
                       f"{frame}_projected": m.projected, f"{frame}_refined": trace["rotations"],
                       f"{frame}_proposal_mcc": trace["library_mcc"], f"{frame}_proposal_leak": trace["library_leak"],
                       f"{frame}_optimizer_exit": np.asarray(trace["exits"])})
    target_dir = root / split
    npz_save(target_dir / f"{model}.npz", compress=True, **arrays)
    json_save(target_dir / f"{model}.json", details)
    print(split, model, "; ".join(row["frame"] + "=" + row["status"] for row in details), flush=True)


def checked_train_lock(root):
    path = root / "train_lock.json"
    lock = load_json(path)
    if path.with_suffix(".sha256").read_text().strip() != sha(path):
        raise ValueError("TRAIN lock changed")
    for f, digest in lock.items():
        if sha(root / "train" / f) != digest:
            raise ValueError(f"TRAIN candidate changed: {f}")
    return lock


def fit(root, split):
    manifest = load_json(root / "source_manifest.json")
    destination = root / split
    destination.mkdir(exist_ok=False)
    if split == "train":
        allowed = [root / "oracle_inputs" / split / (m + ".npz") for m in PANEL]
        guard(allowed, destination, [Path(sys.base_prefix), LAB, Path(np.__file__).parents[1]])
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(lambda model: solve_model(root, model, split, manifest), PANEL))


def replay(root):
    checked_train_lock(root)
    manifest = load_json(root / "source_manifest.json")
    out = []
    for model in PANEL:
        with np.load(root / "train" / f"{model}.npz", allow_pickle=False) as arrays:
            for split in ("validation", "test"):
                item = get(root, model, split, manifest)
                for frame in FRAMES:
                    v = item["z"] if frame == "s9" else item["scaled"]
                    star = item[frame + "_star"]
                    leakage = manifest["models"][model]["threshold"]
                    baseline, _, _ = historical(item["T"], v, star, 0, leakage)
                    target = baseline["mcc"] - .05
                    r, c, perm = historical(item["T"], v, arrays[frame + "_R"], target, leakage)
                    out.append(dict(model=model, frame=frame, split=split, target=target, threshold=leakage, **r))
                    npz_save(root / "replay" / f"{model}_{split}_{frame}.npz", signed=c, matching=perm)
    csv_save(root / "results" / "train_oracle_replay.csv", out)


def summarize(root):
    rows = {s: [row for model in PANEL for row in load_json(root / s / (model + ".json"))] for s in ("train", "test")}
    for split, records in rows.items():
        csv_save(root / "results" / f"{split}_oracle.csv", records)
    with (root / "results/train_oracle_replay.csv").open(encoding="utf-8") as f:
        replication = list(csv.DictReader(f))
    table = []
    for frame in FRAMES:
        test = [r for r in rows["test"] if r["frame"] == frame]
        row = dict(frame=frame, denominator=len(PANEL),
                   rstar_passed=sum(r["rstar_leak"] < r["threshold"] for r in test),
                   test_witnesses=sum(r["status"] == "witness" for r in test),
                   test_excluded=sum(r["status"] == "excluded_by_upper_bound" for r in test),
                   test_unresolved=sum(r["status"] == "unresolved" for r in test),
                   train_witnesses=sum(r["status"] == "witness" for r in rows["train"] if r["frame"] == frame),
                   train_oracle_val_pass=sum(r["passed"] == "True" for r in replication
                                             if r["frame"] == frame and r["split"] == "validation"),
                   train_oracle_test_pass=sum(r["passed"] == "True" for r in replication
                                              if r["frame"] == frame and r["split"] == "test"))
        table.append(row)
    csv_save(root / "results/summary.csv", table)
    candidates = [p for p in root.rglob("*") if p.is_file() and "oracle_inputs" not in p.parts]
    archive = pack(root.parent, root, sorted(candidates))
    report = LAB / "reports" / root.name
    report.mkdir(parents=True, exist_ok=True)
    for name in ("summary.csv", "test_oracle.csv", "train_oracle_replay.csv"):
        (report / name).write_bytes((root / "results" / name).read_bytes())
    json_save(report / "archive.json", dict(name=archive.name, sha256=sha(archive)))
    print(json.dumps(table))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("all", "train", "test"), default="all")
    p.add_argument("--root", type=Path, default=OUT / "ORTHO01")
    args = p.parse_args()
    root = args.root.resolve()
    if args.phase == "all":
        prepare(root)
        subprocess.run([sys.executable, "-B", __file__, "--phase", "train", "--root", str(root)], check=True)
        lock = {f.name: sha(f) for f in sorted((root / "train").iterdir())}
        path = root / "train_lock.json"
        json_save(path, lock)
        path.with_suffix(".sha256").write_text(sha(path) + "\n", encoding="ascii")
        replay(root)
        subprocess.run([sys.executable, "-B", __file__, "--phase", "test", "--root", str(root)], check=True)
        summarize(root)
    else:
        if args.phase == "test":
            checked_train_lock(root)
        fit(root, args.phase)


if __name__ == "__main__":
    main()
