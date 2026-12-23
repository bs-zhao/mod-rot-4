"""Eval-only affine/cubic coordinate diagnosis after a verified blind wave lock."""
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

from dsc.common import DEFAULT_OUT, LAB, PANEL, json_save, load_json, locations, sha, npz_save
from dsc.direct.basis import monomials
from dsc.direct.moments import energy
from dsc.numerics import normal_projection
from dsc.report import csv_save, pack
from dsc.search import Objective, aligned_distance, library, search
from run_all import verified_lock


def bridges(v, target, train, test):
    center = v[train].mean(0)
    sd = np.sqrt(v[train].var(0).mean())
    u = (v - center) / sd
    summaries, fits = {}, {}
    for degree in (1, 3):
        b = monomials(u, degree)[0]
        bt = b[train]
        reg = np.diag(np.maximum(np.mean(bt * bt, axis=0), 1e-12))
        coef = np.linalg.solve(bt.T @ bt / len(bt) + 1e-5 * reg, bt.T @ target[train] / len(bt))
        out = b @ coef
        g = monomials(u, degree)[1]
        h = monomials(u, degree)[2]
        jac = np.einsum("nba,bi->nia", g, coef) / sd
        hmap = np.einsum("nbac,bi->niac", h, coef) / sd**2
        summaries[degree] = (float(np.mean((target[test] - out[test])**2)),
                             float(np.mean((target[train] - out[train])**2)))
        fits[degree] = (out, jac, hmap)
    return fits, summaries


def probe(source_root, model, output):
    import torch
    torch.set_num_threads(1)
    repo = LAB.parents[1]
    for sub in ("metric_lab/12_functional_structure", "metric_lab/03_s9_metric_curves",
                "models/src", "nn/src"):
        sys.path.insert(0, str(repo / sub))
    from oracle_surface import oracle
    from types import SimpleNamespace
    source, evaluation = locations(source_root, model)
    with np.load(source, allow_pickle=False) as f:
        z, x, xm, xs, starts, counts = (f[k] for k in ("z", "x", "x_mean", "x_std", "starts", "counts"))
        train, test = f["split_train"], f["split_test"]
        bank = f["fixed_bank"] if "fixed_bank" in f else None
    with np.load(evaluation, allow_pickle=False) as f:
        t = f["T"]
        if not np.array_equal(test, f["test"]):
            raise ValueError("Changed TEST split")
        star = f["s9|R_star"]
    mean = t[train].mean(0)
    sd = t[train].std(0)
    tv = (t - mean) / sd
    fwd, scores = bridges(z, tv, train, test)
    _, inverse = bridges(tv, (z - z[train].mean(0)) / z[train].std(0), train, test)
    begin = np.random.default_rng(150271)
    pool = begin.choice(train, 64, replace=False)
    lo, hi = tv[train].min(0), tv[train].max(0)
    eligible = np.ones(len(pool), dtype=bool)
    for degree in (1, 3):
        fit = fwd[degree][0][pool]
        eligible &= ((fit >= lo) & (fit <= hi)).all(axis=1)
    ids = pool[eligible][:24]
    p = x.shape[1]
    if len(ids) < 4:
        return [dict(model=model, status="low_common_map_support", common=len(ids), attempted=len(pool))]
    k = len(mean)
    xpanel = (bank[begin.choice(len(bank), size=16, replace=False)] if bank is not None else
              x[starts[train[:16]] + np.array([begin.integers(counts[i]) for i in train[:16]])])
    pl = SimpleNamespace(x_mean=xm, x_std=xs)
    source_formula = oracle(model, pl, mean, sd, t[train[:4]], xpanel)
    def fn(v, stimulus):
        y = source_formula(torch.cat((v, stimulus)))
        return y if model.endswith("L") else y.sigmoid()
    points = torch.as_tensor(np.tile((xpanel - xm) / xs, (len(ids), 1)), dtype=torch.float64)
    grad = torch.func.vmap(torch.func.grad(fn, argnums=0))
    hess = torch.func.vmap(torch.func.hessian(fn, argnums=0))
    generated, summaries = {}, []
    for name, degree in (("ideal_T", None), ("affine_V_to_T", 1), ("cubic_V_to_T", 3)):
        v = tv[ids] if degree is None else fwd[degree][0][ids]
        vv = torch.as_tensor(np.repeat(v, len(xpanel), axis=0), dtype=torch.float64)
        g = grad(vv, points).detach().numpy().reshape(len(ids), -1, k)
        h = hess(vv, points).detach().numpy().reshape(len(ids), -1, k, k)
        warp_fraction = 0.
        if degree is not None:
            _, j, ht = fwd[degree]
            warp = np.einsum("nxi,niab->nxab", g, ht[ids])
            j = j[ids]
            h = np.einsum("nia,nxij,njb->nxab", j, h, j, optimize=True) + warp
            g = np.einsum("nxi,nia->nxa", g, j)
            warp_fraction = np.linalg.norm(warp) / max(np.linalg.norm(h), 1e-20)
        normal = []
        for gi, hi0 in zip(g, h):
            n, _, _ = normal_projection(gi, hi0, np.full(len(gi), 1 / len(gi)))
            if n is not None:
                normal.append(n)
        normal_ratio = (float(np.linalg.norm(normal) / (np.linalg.norm(h) / np.sqrt(len(xpanel))))
                        if len(normal) == len(ids) and np.linalg.norm(h) > 1e-20 else None)
        generated[name] = h
        reference = np.eye(k) if degree is None else star
        for metric in ("ajd", "sl0", "interaction"):
            obj = Objective(energy(h.reshape(-1, k, k)), metric)
            desc, rs = search(obj, library(k, 64 if k < 6 else 256, 31, "P0"), 3, "P0")
            row = dict(model=model, bridge=name, metric=metric, status=desc["status"], common=len(ids),
                       attempted=len(pool), warp_fraction=float(warp_fraction), normal_ratio=normal_ratio,
                       V_to_T_affine_TEST_mse=scores[1][0], V_to_T_cubic_TEST_mse=scores[3][0],
                       T_to_V_affine_TEST_mse=inverse[1][0], T_to_V_cubic_TEST_mse=inverse[3][0],
                       anchor_measure="actual_T_reference_stimulus_panel_eval_only")
            if rs is not None:
                r = rs[desc["best"]]
                row.update(relative_reference_loss_gap=float((obj(reference) - obj(r)) / desc["probe_range"]),
                           rotation_distance_to_reference=aligned_distance(r, reference))
            summaries.append(row)
    npz_save(output / (model + "_oracle_hessian.npz"), compress=True, **generated)
    return summaries


def run(args):
    if args.model:
        allowed = verified_lock(args.output_root / args.parent)
        if not any(job['model'] == args.model for job in allowed['included'].values()):
            raise PermissionError('Model is missing from the blind lock')
        report = probe(Path(args.source_root), args.model, args.work)
        json_save(args.work / (args.model + ".json"), report)
        return
    output = args.output_root
    parent = output / args.parent
    lock = verified_lock(parent)
    state = load_json(parent / "manifest/run.json")
    d = output / args.run_id
    d.mkdir(exist_ok=False)
    json_save(d / "manifest.json", dict(stage="EVAL", parent=args.parent, parent_lock_sha=sha(parent / "locks/candidate_lock.json"),
              code_sha=sha(Path(__file__)), models=PANEL, parent_jobs=len(lock["included"])))
    def model_job(model):
        with (d / (model + ".log")).open("w") as f:
            p = subprocess.run([sys.executable, "-B", str(Path(__file__)), "--model", model,
                                "--source-root", state["source_root"], "--work", str(d), "--output-root", str(output), "--parent", args.parent], stdout=f, stderr=subprocess.STDOUT)
        if p.returncode:
            return [dict(model=model, status="oracle_error", exit_code=p.returncode)]
        return load_json(d / (model + ".json"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = [p for group in pool.map(model_job, PANEL) for p in group]
    csv_save(d / "bridge_diagnostics.csv", rows)
    csv_save(d / "large_array_index.csv", [dict(path=p.name, sha=sha(p), bytes=p.stat().st_size)
                                           for p in sorted(d.glob("*.npz"))])
    archive = pack(output, d, sorted(p for p in d.iterdir() if p.suffix in {".json", ".csv", ".log"}))
    compact = LAB / "reports" / args.run_id
    compact.mkdir(parents=True, exist_ok=True)
    for stem in ("manifest.json", "bridge_diagnostics.csv"):
        (compact / stem).write_bytes((d / stem).read_bytes())
    json_save(compact / "archive.json", dict(file=archive.name, sha=sha(archive)))
    print(archive)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--parent", default="DSCE01")
    p.add_argument("--run-id", default="DSCE_EVAL")
    p.add_argument("--model", choices=PANEL)
    p.add_argument("--source-root")
    p.add_argument("--work", type=Path)
    run(p.parse_args())
