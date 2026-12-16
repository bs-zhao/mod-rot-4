"""Orthogonal geometry-only DSC-00 controls on the full frozen panel."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from pathlib import Path

import numpy as np

from dsc.common import DEFAULT_OUT, FRAMES, LAB, PANEL, json_save, load_json, npz_save, sha
from dsc.report import csv_save, pack
from dsc.search import library, search
from run_all import create_lock, verified_lock


CONTROLS = ("identity", "pca", "orthogonal_kurtosis")


def solve(payload, direct_sha, frame):
    if sha(payload) != direct_sha:
        raise ValueError("Frozen inputs changed")
    with np.load(payload, allow_pickle=False) as f:
        v = f["z"][f["train"]]
        if frame == "s9_2":
            v = (v - f["center"]) / f["scale"]
    v -= v.mean(0)
    k = v.shape[-1]
    cov = v.T @ v / len(v)
    _, axes = np.linalg.eigh(cov)
    pca = axes[:, ::-1].T
    raw_fourth = np.einsum("ni,nj,nk,nl->ijkl", v, v, v, v, optimize=True) / len(v)
    flat = raw_fourth.reshape(k * k, k * k)
    def excess(rotation):
        rr = (rotation[..., :, :, None] * rotation[..., :, None, :]).reshape(*rotation.shape[:-2], k, k * k)
        m4 = np.sum((rr @ flat) * rr, axis=-1)
        m2 = np.sum((rotation @ cov) * rotation, axis=-1)
        # Simultaneous orthogonal contrast. No output whitening or rescaling.
        return -np.abs(m4 / np.maximum(m2 * m2, 1e-20) - 3).sum(axis=-1)
    probes = library(k, 64 if k < 6 else 256, 31, "P0")
    result, finalists = search(excess, probes, 3, "P0")
    rs = {"identity__R": np.eye(k), "pca__R": pca}
    if finalists is not None:
        rs["orthogonal_kurtosis__R"] = finalists[result["best"]]
    return rs


def blind(output, run):
    root = output / run
    root.mkdir(exist_ok=False)
    info = load_json(output / "frozen_inputs/source_manifest.json")
    manifest = root / "manifest/run.json"
    registry = root / "registry/registry.json"
    json_save(manifest, dict(source_root=info["source_root"], sources=info["models"], code_sha=sha(Path(__file__))))
    json_save(registry, dict(controls=CONTROLS, seed=31))
    jobs = {}
    for model in PANEL:
        for frame in FRAMES:
            key = f"{model}_{frame}"
            sub = root / "jobs" / key
            a = output / "frozen_inputs/direct" / f"{model}.npz"
            out = solve(a, info["models"][model]["direct_sha"], frame)
            npz_save(sub / "rotations_and_moments.npz", compress=True, **out)
            json_save(sub / "blind.json", dict(candidates=[]))
            jobs[key] = dict(job=key, model=model, frame=frame, status="ok",
                             files={p.name: sha(p) for p in sub.iterdir()})
    create_lock(root, jobs, jobs, registry)
    print(run, "locked", len(jobs), "jobs", flush=True)


def evaluate(output, run):
    from dsc.eval_only.recovery import evaluate_one
    root = output / run
    lock = verified_lock(root)
    manifest = load_json(root / "manifest/run.json")
    results = []
    for job in lock["included"].values():
        model, frame = job["model"], job["frame"]
        p = root / "jobs" / job["job"] / "rotations_and_moments.npz"
        rr, ut, truth = evaluate_one(model, frame, manifest["source_root"], manifest["sources"][model], p)
        npz_save(root / "eval" / f"{job['job']}_UT.npz", compress=True, **ut)
        data = {r["config"]: r for r in rr}
        results.extend(dict(model=model, frame=frame, truth_sha=truth, **data.get(config, dict(
            config=config, status="flat", passed=False))) for config in CONTROLS)
    csv_save(root / "results/REF00_recovery.csv", results)
    groups = [dict(frame=frame, config=config, denominator=30, passed=sum(
        r["frame"] == frame and r["config"] == config and r["passed"] for r in results))
        for frame in FRAMES for config in CONTROLS]
    csv_save(root / "results/REF00_summary.csv", groups)
    archive = pack(output, root, sorted(p for p in root.rglob("*") if p.suffix in {".json", ".csv"}))
    report = LAB / "reports" / run
    report.mkdir(exist_ok=True, parents=True)
    (report / "REF00_summary.csv").write_bytes((root / "results/REF00_summary.csv").read_bytes())
    json_save(report / "archive.json", dict(file=archive.name, sha=sha(archive)))
    print(groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--run-id", default="DSC_REF00")
    p.add_argument("--phase", choices=("blind", "evaluate"), required=True)
    args = p.parse_args()
    (blind if args.phase == "blind" else evaluate)(args.output_root, args.run_id)
