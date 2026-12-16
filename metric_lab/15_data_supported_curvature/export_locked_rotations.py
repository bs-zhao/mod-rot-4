"""Export the unique VAL-D reranked rotations for the panel-wide VAL-A choice."""
import argparse
from pathlib import Path

import numpy as np

from dsc.common import DEFAULT_OUT, PANEL, json_save, npz_save, sha
from run_all import verified_lock


def export(output, name):
    run = output / name
    lock = verified_lock(run)
    selected = lock.get("val_a_selection")
    if not selected:
        raise ValueError("This run has no one-configuration VAL-A panel choice")
    if isinstance(selected, dict):
        frame = selected["frame"]
        cfg = selected["config"]
    else:
        _, cfg = selected
        frame = "s9"
    result, status = {}, {}
    for job in lock["included"].values():
        if job["frame"] != frame:
            continue
        key = job["model"]
        with np.load(run / "jobs" / job["job"] / "rotations_and_moments.npz", allow_pickle=False) as f:
            target = cfg + "__DEP"
            if target not in f:
                status[key] = dict(status="missing_independent_R")
                continue
            r = f[target]
            orth_error = float(np.linalg.norm(r @ r.T - np.eye(len(r))))
            if orth_error >= 1e-8:
                raise ValueError(f"Locked rotation not orthogonal: {key}")
            if key in result:
                raise ValueError(f"Ambiguous locked candidate: {key}")
            result[key] = r
            status[key] = dict(status="ok", orthogonality_error=orth_error)
    deployment = output / "deployment_candidates" / (name + "_val_d_R.npz")
    if deployment.exists():
        raise FileExistsError(deployment)
    npz_save(deployment, compress=True, **result)
    manifest = dict(run=name, config=cfg, frame=frame, coding="row U = V @ R.T",
                    panel_count=len(PANEL), produced=len(result), lock_sha=sha(run / "locks/candidate_lock.json"),
                    deployment_sha=sha(deployment), models=status)
    json_save(deployment.with_suffix(".json"), manifest)
    print(deployment, len(result), "/", len(PANEL))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--run-id", default="DSCA03")
    args = p.parse_args()
    export(args.output_root, args.run_id)
