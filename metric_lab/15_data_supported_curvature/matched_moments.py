"""Compare weak estimated moments with matched AD on the F-only track."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from dsc.common import DEFAULT_OUT, LAB, PANEL, json_save, load_json, npz_save, sha
from dsc.direct.basis import weights
from dsc.direct.moments import State, estimate
from dsc.io import Observations
from dsc.report import csv_save, pack
from run_all import verified_lock


class FrozenResponses:
    def __init__(self, observed, decoder):
        self.observed, self.decoder = observed, decoder

    def __getattr__(self, name):
        return getattr(self.observed, name)

    def batches(self, ids, cap, seed):
        for v, x, _, w in self.observed.batches(ids, cap, seed):
            z = np.broadcast_to(v[:, None, :], (*w.shape, v.shape[-1]))
            y = self.decoder.values(z.reshape(-1, v.shape[-1]), x.reshape(-1, x.shape[-1])).reshape(w.shape)
            yield v, x, y, w


def agreement(a, b):
    aa, bb = np.linalg.norm(a), np.linalg.norm(b)
    return dict(relative_mismatch=float(np.linalg.norm(a - b) / max(aa, bb, 1e-12)),
                cosine=float(np.sum(a * b) / max(aa * bb, 1e-20)),
                first_norm=float(aa), second_norm=float(bb))


def compare(output, model, work):
    import torch
    torch.set_num_threads(1)
    from dsc.frozen_decoder import FrozenDecoder
    row = load_json(output / "frozen_inputs/source_manifest.json")["models"][model]
    frame = "s9"
    obs = Observations.load(output / "frozen_inputs" / "direct" / f"{model}.npz", row["direct_sha"], frame)
    decoder = FrozenDecoder(output / "frozen_inputs" / "frozen_decoder" / f"{model}.pt", frame)
    rng = np.random.default_rng([31, 165])
    nuisance = rng.permutation(obs.train)[:384]
    independent = rng.permutation(obs.val_d)[:128]
    cap = 8
    state = State.fit(obs, nuisance, cap, 31, 16, 3)
    observed = estimate(state, obs, independent, cap, 31, 3)
    decoded = estimate(state, FrozenResponses(obs, decoder), independent, cap, 31, 3)
    sums = {family: [] for family in ("phd", "phd_x", "stein", "gmm", "compact", "riesz")}
    k = obs.v.shape[-1]
    for v, x, _, w in obs.batches(independent, cap, 31):
        u = state.frame(v)
        uv = np.broadcast_to(u[:, None, :], (*w.shape, k))
        vv = np.broadcast_to(v[:, None, :], (*w.shape, k))
        hx = decoder.derivatives(vv.reshape(-1, k), x.reshape(-1, x.shape[-1]))[1]
        h = hx[:, :k, :k].reshape(*w.shape, k, k)
        xb = state.x_basis.evaluate(x)
        phi = weights(u)[0]
        sums["phd"].append(np.einsum("nt,ntab->nab", w, h)[:, None])
        sums["phd_x"].append(np.einsum("nt,ntx,ntab->nxab", w, xb, h))
        b = np.einsum("nt,ntx,nv,ntab->nxvab", w, xb, phi, h, optimize=True).reshape(len(v), -1, k, k)
        for family in ("stein", "gmm", "riesz"):
            sums[family].append(b)
        group = state.x_basis.groups(x)
        bump = state.compact.derivatives(u)[0]
        logq = state.mixture.evaluate(u, derivatives=False)[:, None] if obs.bank else state.mixture.evaluate(
            uv, state.x_basis.transform(x), derivatives=False)
        c = np.einsum("nt,ntx,nv,ntab->nxvab", w * np.exp(-np.maximum(logq, -18)), group, bump, h, optimize=True)
        sums["compact"].append(c.reshape(len(v), -1, k, k))
    info, arrays = [], {}
    for family, data in sums.items():
        y = observed.h[family].mean(0)
        f = decoded.h[family].mean(0)
        ad = np.concatenate(data).mean(0)
        for x, z, pair in ((f, ad, "weak_decoder_vs_AD_decoder"), (y, f, "weak_observed_vs_weak_decoder"),
                           (y, ad, "weak_observed_vs_AD_decoder")):
            info.append(dict(model=model, frame=frame, estimator=family, comparison=pair, track="F",
                             channel="p" if obs.kind == "binary" else "continuous", **agreement(x, z)))
        arrays[family + "__observed"] = y
        arrays[family + "__weak_frozen"] = f
        arrays[family + "__ad_frozen"] = ad
    npz_save(work / (model + "_matched_moments.npz"), compress=True, **arrays)
    json_save(work / (model + ".json"), info)


def run(args):
    output = args.output_root.resolve()
    if args.model:
        compare(output, args.model, args.work)
        return
    lock = verified_lock(output / "DSCA02")
    inherit = verified_lock(output / "DSCC01")
    run_dir = output / args.run_id
    run_dir.mkdir(exist_ok=False)
    json_save(run_dir / "manifest.json", dict(track="F", source="fixed_s9_actual_observed_rows", seeds=[31],
              subjects_nuisance=384, subjects_independent=128, trials=8, model_count=30,
              parents={"DSCA02": len(lock["included"]), "DSCC01": len(inherit["included"])},
              executable=sys.executable, code_sha=sha(Path(__file__))))
    def job(model):
        with (run_dir / (model + ".log")).open("w") as f:
            p = subprocess.run([sys.executable, "-B", str(Path(__file__)), "--model", model, "--work",
                                str(run_dir), "--output-root", str(output)], stdout=f, stderr=subprocess.STDOUT)
        return load_json(run_dir / (model + ".json")) if not p.returncode else [
            dict(model=model, status="error", exit_code=p.returncode)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = [r for sub in pool.map(job, PANEL) for r in sub]
    csv_save(run_dir / "matched_measure.csv", rows)
    csv_save(run_dir / "large_array_index.csv", [dict(path=p.name, sha=sha(p), bytes=p.stat().st_size)
                                                 for p in sorted(run_dir.glob("*.npz"))])
    archive = pack(output, run_dir, sorted(p for p in run_dir.iterdir() if p.suffix in {".json", ".csv", ".log"}))
    report = LAB / "reports" / args.run_id
    report.mkdir(parents=True, exist_ok=True)
    (report / "matched_measure.csv").write_bytes((run_dir / "matched_measure.csv").read_bytes())
    json_save(report / "archive.json", dict(file=archive.name, sha=sha(archive), status_rows=len(rows)))
    print(archive)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--run-id", default="DSC_MATCHED")
    p.add_argument("--model", choices=PANEL)
    p.add_argument("--work", type=Path)
    run(p.parse_args())
