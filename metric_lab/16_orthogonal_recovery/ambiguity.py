"""Empirical local gate stability and witnessed alternative orthogonal rotations."""
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from run import (
    FRAMES, LAB, OUT, PANEL, checked_train_lock, csv_save, get, historical,
    json_save, load_json, npz_save, pack, sha,
)
from orthogonal import Moments, readout


def radius(c, stat, condition):
    k = len(c)
    a = np.abs(c)
    values = sorted((float(a[np.arange(k), p].mean()) for p in permutations(range(k))), reverse=True)
    gap = values[0] - values[1]
    # Along exp(tK) R, every correlation entry has derivative at most
    # condition * ||K||_2. Both competing mean assignment scores can move.
    return max(0., min(stat["mcc_margin"], stat["real_leakage_margin"], gap / 2) - 1e-9) / condition


def alternatives(correlation, base, witness, condition, target, cap):
    stat = min(radius(correlation, base, condition), np.pi / 2)
    k = len(witness)
    found = []
    for left, right in combinations(range(k), 2):
        for degrees in (5, 10, 15, 20, 25, 30, 35, 40, 45):
            for sign in (-1, 1):
                theta = np.deg2rad(degrees * sign)
                q = np.eye(k)
                q[left, left] = q[right, right] = np.cos(theta)
                q[left, right] = -np.sin(theta)
                q[right, left] = np.sin(theta)
                found.append((degrees, q @ witness))
    return stat, found


def main():
    prior = OUT / "ORTHO01"
    checked_train_lock(prior)
    manifest = load_json(prior / "source_manifest.json")
    dest = OUT / "O03"
    dest.mkdir(exist_ok=False)
    all_rows, arrays = [], {}
    for model in PANEL:
        item = get(prior, model, "test", manifest)
        t = item["T"]
        cap = manifest["models"][model]["threshold"]
        with np.load(prior / "train" / f"{model}.npz", allow_pickle=False) as f:
            for frame in FRAMES:
                v = item["z"] if frame == "s9" else item["scaled"]
                reference, fit = item[frame + "_star"], f[frame + "_R"]
                target = historical(t, v, reference, 0., cap)[0]["mcc"] - .05
                geom = Moments.from_data(t, v)
                base, c, _ = historical(t, v, fit, target, cap)
                if not base["passed"]:
                    raise ValueError(f"No TRAIN-to-TEST witness for {model} {frame}")
                guaranteed, candidates = alternatives(c, base, fit, geom.condition, target, cap)
                viable = []
                for degrees, r in candidates:
                    mcc, leak, _ = readout(geom.correlation(r))
                    if mcc >= target and leak < cap:
                        viable.append((degrees, r, mcc, leak))
                top = max(viable, key=lambda a: a[0]) if viable else (0, fit, base["mcc"], base["leakage"])
                # Re-evaluate the selected extreme with the full frozen implementation.
                confirm = historical(t, v, top[1], target, cap)[0]
                if not confirm["passed"]:
                    raise ValueError(f"Perturbation failed exact historical check: {model} {frame}")
                all_rows.append(dict(model=model, frame=frame,
                                     certified_skew_opnorm_degrees=float(np.rad2deg(guaranteed)),
                                     largest_passing_plane_degrees=top[0], feasible_probes=len(viable),
                                     total_probes=len(candidates), perturbed_mcc=confirm["mcc"],
                                     perturbed_leakage=confirm["leakage"]))
                arrays[f"{model}_{frame}"] = top[1]
    csv_save(dest / "angular_stability.csv", all_rows)
    npz_save(dest / "alternative_oracle_rotations.npz", compress=True, **arrays)
    Path(dest / "interpretation.md").write_text(
        "Oracle-only TEST perturbations of each TRAIN-locked rotation. The angle guarantee is a bound "
        "on the operator norm of the skew generator, with a floating-point safety margin. Passing the "
        "empirical MCC/leakage gate on a neighborhood is weaker than observational equivalence of the "
        "generating model. Fixed angles and directions were chosen for diagnosis, and results are not blind.\n",
        encoding="utf-8")
    z = pack(OUT, dest, sorted(dest.iterdir()))
    reports = LAB / "reports/O03"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "angular_stability.csv").write_bytes((dest / "angular_stability.csv").read_bytes())
    json_save(reports / "archive.json", dict(name=z.name, sha256=sha(z)))
    print(z)


if __name__ == "__main__":
    main()
