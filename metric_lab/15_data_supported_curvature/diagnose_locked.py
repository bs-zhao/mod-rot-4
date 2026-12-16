"""Post-lock diagnostic of rotation objective preferences relative to frozen R_star."""
import argparse
from pathlib import Path

import numpy as np

from dsc.common import DEFAULT_OUT, locations, load_json, sha
from dsc.direct.moments import energy
from dsc.report import csv_save
from dsc.search import Objective, aligned_distance
from run_all import verified_lock


def run(output, names):
    for name in names:
        folder = output / name
        lock = verified_lock(folder)
        manifest = load_json(folder / "manifest/run.json")
        table = []
        for job in lock["included"].values():
            model, frame = job["model"], job["frame"]
            sub = folder / "jobs" / job["job"]
            blind = load_json(sub / "blind.json")
            _, source = locations(manifest["source_root"], model)
            truth_digest = sha(source)
            with np.load(source, allow_pickle=False) as f:
                reference = f[f"{frame}|R_star"]
            with np.load(sub / "rotations_and_moments.npz", allow_pickle=False) as data:
                for row in blind["candidates"]:
                    if row["status"] != "ok" or row["metric"] == "sl0_gradient":
                        continue
                    config = row["config"]
                    est, correction, metric = config.split("__")
                    gt = data[f"{est}__{correction}"]
                    r_train = data[f"{config}__R"]
                    obj = Objective(gt, metric)
                    delta_train = float((obj(reference) - obj(r_train)) / row["probe_range"])
                    runtime = dict(run_id=name, model=model, frame=frame, estimator=est, config=config,
                                   truth_sha=truth_digest, normalized_blind_advantage_train=delta_train,
                                   train_signed_permutation_distance=aligned_distance(r_train, reference),
                                   near_optimum_dispersion=row["near_optimum_dispersion"],
                                   min_pair_separation=row["min_pair_separation"],
                                   local_minimum_curvature=row["min_local_curvature"])
                    if correction == "square" and f"{config}__DEP" in data:
                        hold = Objective(energy(data[f"{est}__signed_vald"]), metric)
                        r_out = data[f"{config}__DEP"]
                        runtime.update(validation_d_signed_permutation_distance=aligned_distance(r_out, reference),
                                       normalized_blind_advantage_validation_d=float(
                                           (hold(reference) - hold(r_out)) / row["probe_range"]))
                    table.append(runtime)
        dest = output / "postlock_diagnostics" / f"{name}_objective_vs_supervised.csv"
        if dest.exists():
            raise FileExistsError(dest)
        csv_save(dest, table)
        print(dest, len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--run-id", nargs="+", default=["DSCA01", "DSCA02"])
    args = p.parse_args()
    run(args.output_root, args.run_id)
