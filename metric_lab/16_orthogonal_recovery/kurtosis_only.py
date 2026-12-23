"""Repeat the original pure-Z orthogonal kurtosis control on disjoint TRAIN cohorts."""
from pathlib import Path
import sys

import numpy as np

from run import (
    FRAMES, LAB, OUT, PANEL, REPO, SOURCE_OUTPUT, checked_train_lock, csv_save,
    get, guard, historical, json_save, load_json, npz_save, pack, sha,
)

sys.path.insert(0, str(REPO / "metric_lab/15_data_supported_curvature"))
from reference_controls import solve
from dsc.search import aligned_distance


def main():
    root = OUT / "O05"
    root.mkdir(exist_ok=False)
    prior = OUT / "ORTHO01"
    manifest = load_json(prior / "source_manifest.json")
    dsource = load_json(SOURCE_OUTPUT / "frozen_inputs/source_manifest.json")["models"]
    already_locked = SOURCE_OUTPUT / "DSC_REF00/locks/candidate_lock.json"
    source = {}
    for model in PANEL:
        path = SOURCE_OUTPUT / "frozen_inputs/direct" / f"{model}.npz"
        if sha(path) != dsource[model]["direct_sha"]:
            raise ValueError("Frozen Z source changed")
        with np.load(path, allow_pickle=False) as f:
            z, tr, c, s = (f[k] for k in ("z", "train", "center", "scale"))
        shuffle = np.random.default_rng([16, 5, 31]).permutation(tr)
        for part, ids in enumerate(np.array_split(shuffle, 3)):
            sub = root / "blind_z" / f"{model}_{part}.npz"
            npz_save(sub, z=z[ids], train=np.arange(len(ids)), center=c, scale=s)
            source[model, part] = (sub, sha(sub))
    derived = {}
    # The worker subprocess is not passed oracle data or exported outcome paths.
    import subprocess
    for model in PANEL:
        result = root / "blind" / f"{model}.npz"
        args = [sys.executable, "-B", __file__, "--only-z", str(result)]
        for part in range(3):
            p, digest = source[model, part]
            args.extend((str(p), digest))
        subprocess.run(args, check=True)
        derived[model] = sha(result)
    lock = root / "blind_lock.json"
    json_save(lock, {"rotations": derived, "Z_inputs": {f"{k[0]}_{k[1]}": v[1] for k, v in source.items()},
                    "old_ref00_lock_sha": sha(already_locked)})
    lock.with_suffix(".sha256").write_text(sha(lock) + "\n", encoding="ascii")
    tested(root, prior, manifest, lock)


def only_z(output, encoded):
    allowed = [Path(encoded[i]) for i in range(0, len(encoded), 2)]
    guard(allowed, output.parent, [Path(sys.base_prefix), LAB, Path(np.__file__).parents[1]])
    arrays = {}
    for i, path in enumerate(allowed):
        for frame in FRAMES:
            r = solve(path, encoded[2*i+1], frame).get("orthogonal_kurtosis__R")
            if r is not None:
                arrays[f"{frame}_{i}"] = r
    npz_save(output, **arrays)


def tested(root, prior, manifest, path):
    checked_train_lock(prior)
    if sha(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("O05 rotation lock was changed")
    lock = load_json(path)
    rows, drows = [], []
    from itertools import combinations
    for model in PANEL:
        candidate = root / "blind" / f"{model}.npz"
        if sha(candidate) != lock["rotations"][model]:
            raise ValueError("O05 blind array was changed")
        with np.load(candidate, allow_pickle=False) as a:
            blind = {k: a[k] for k in a.files}
        downloaded = {s: get(prior, model, s, manifest) for s in ("validation", "test")}
        with np.load(prior / "train" / f"{model}.npz", allow_pickle=False) as x:
            supervised = {f: x[f + "_R"] for f in FRAMES}
        cap = manifest["models"][model]["threshold"]
        for frame in FRAMES:
            available = [(i, blind[f"{frame}_{i}"]) for i in range(3) if f"{frame}_{i}" in blind]
            drows.extend(dict(model=model, frame=frame, split0=i, split1=j, sp_distance=aligned_distance(a, b))
                         for (i, a), (j, b) in combinations(available, 2))
            for split, item in downloaded.items():
                v = item["z"] if frame == "s9" else item["scaled"]
                t = item["T"]
                target = historical(t, v, item[frame + "_star"], 0., cap)[0]["mcc"] - .05
                for i in range(3):
                    key = f"{frame}_{i}"
                    row = dict(model=model, frame=frame, cohort=i, split=split)
                    if key in blind:
                        r = blind[key]
                        stat, _, _ = historical(t, v, r, target, cap)
                        row.update(status="ok", supervised_sp_distance=aligned_distance(r, supervised[frame]), **stat)
                    else:
                        row.update(status="undefined", passed=False)
                    rows.append(row)

    csv_save(root / "cohort_recovery.csv", rows)
    csv_save(root / "cohort_rotation_distance.csv", drows)
    output = []
    for frame in FRAMES:
        for split in ("validation", "test"):
            candidates = [r for r in rows if r["frame"] == frame and r["split"] == split]
            sets = [{r["model"] for r in candidates if r["cohort"] == i and r["passed"]} for i in range(3)]
            output.append(dict(frame=frame, split=split, denominator=len(PANEL), cohort_0=len(sets[0]),
                               cohort_1=len(sets[1]), cohort_2=len(sets[2]), all_three=len(set.intersection(*sets))))
    csv_save(root / "summary.csv", output)
    archive = pack(OUT, root, sorted(p for p in root.rglob("*") if p.is_file() and "blind_z" not in p.parts))
    report = LAB / "reports/O05"
    report.mkdir(parents=True, exist_ok=True)
    (report / "summary.csv").write_bytes((root / "summary.csv").read_bytes())
    (report / "cohort_rotation_distance.csv").write_bytes((root / "cohort_rotation_distance.csv").read_bytes())
    json_save(report / "archive.json", dict(name=archive.name, sha256=sha(archive)))
    print(output)


if __name__ == "__main__":
    if "--only-z" in sys.argv:
        only_z(Path(sys.argv[2]), sys.argv[3:])
    else:
        main()
