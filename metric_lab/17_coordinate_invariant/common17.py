"""Paths, imports and frozen reference conventions for Lab 17."""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
from pathlib import Path
import sys

import numpy as np

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
OUT = ROOT / "outputs/metric_lab/17_coordinate_invariant"
LAB15 = Path("C:/Users/bings/.codex/worktrees/lab15-data-supported-curvature/mod-rot-4/outputs/metric_lab/15_data_supported_curvature")
LAB16 = Path("C:/Users/bings/.codex/worktrees/lab16-orthogonal-recovery/mod-rot-4/outputs/metric_lab/16_orthogonal_recovery")
W5 = Path("D:/Projects/rotation/mod-rot-4/outputs/metric_lab/12_functional_structure/W5col")
sys.path[:0] = [str(ROOT / "metric_lab/15_data_supported_curvature"),
                str(ROOT / "metric_lab/12_functional_structure"),
                str(ROOT / "metric_lab/07_unified_benchmark"),
                str(ROOT / "metric_lab/06_wave1_screen"),
                str(ROOT / "metric_lab/03_s9_metric_curves"),
                str(ROOT / "metric_lab/16_orthogonal_recovery")]
from dsc.common import FRAMES, PANEL, json_save, load_json, npz_save, sha
from dsc.report import csv_save, pack, verify_zip
from dsc.eval_only.recovery import match
from dsc.search import aligned_distance


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def historical_metrics():
    passed = {}
    for row in records(W5 / "results/oracle_recovery.csv"):
        passed.setdefault((row["metric"], row["variant"]), {})[row["toy"]] = row["practical"] == "True"
    return sorted(m for m, f in passed if f == FRAMES[0] and all(
        len(passed.get((m, ff), {})) == 30 and all(passed[m, ff].values()) for ff in FRAMES))


def truth_inputs(model):
    rr = LAB16 / "ORTHO01"
    manifest = load_json(rr / "source_manifest.json")["models"][model]
    out = {}
    for split in ("train", "validation", "test"):
        f = rr / "oracle_inputs" / split / (model + ".npz")
        if sha(f) != manifest["inputs"][split]:
            raise ValueError(f"Lab 16 payload changed for {model} {split}")
        with np.load(f, allow_pickle=False) as a:
            out[split] = {k: a[k] for k in a.files}
    return out, manifest["threshold"]


def summarize_archive(run, include, files):
    root = OUT / run
    z = pack(OUT, root, sorted(set(include)))
    summary = LAB / "reports" / run
    summary.mkdir(parents=True, exist_ok=True)
    for f in files:
        (summary / f.name).write_bytes(f.read_bytes())
    json_save(summary / "archive.json", dict(name=z.name, sha256=sha(z)))
    print(z, flush=True)


def ok(t, v, star, rotation, leak):
    base = match(t, v @ star.T)[0]
    met = match(t, v @ rotation.T)[0]
    return bool(met["MCC"] >= base["MCC"] - .05 and met["leak_max"] < leak), met
