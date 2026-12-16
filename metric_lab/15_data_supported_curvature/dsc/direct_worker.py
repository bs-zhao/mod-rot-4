"""Single blind job. Run in a separate process from the recovery evaluator."""
import argparse
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy

from dsc.common import json_save, npz_save
from dsc.direct.moments import State, cluster_reliability, energy, estimate, whiten
from dsc.firewall import guard
from dsc.io import Observations
from dsc.registry import BUDGETS, MEASURES, RULES
from dsc.search import Objective, aligned_distance, library, search


def solve(path, digest, output, frame, stage, seed, sseed):
    begin = perf_counter()
    budget = BUDGETS[stage]
    output.mkdir(parents=True, exist_ok=True)
    guard([path], output, [Path(sys.base_prefix), Path(__file__).resolve().parent, Path(scipy.__file__).parents[1]])
    obs = Observations.load(path, digest, frame)
    rng = np.random.default_rng([seed, 154])
    train = rng.permutation(obs.train)
    if budget["subjects"]:
        train = train[:budget["subjects"]]
    nuisance, left, right = np.split(train, (len(train) * 2 // 5, len(train) * 7 // 10))
    cap = budget["trials"]
    degree = budget["degree"]
    state = State.fit(obs, nuisance, cap, seed, budget["centers"], degree)
    parts = [estimate(state, obs, ids, cap, seed, degree) for ids in (left, right, obs.val_a, obs.val_d)]
    a, b, va, vd = parts
    k = obs.v.shape[1]
    idx = int(k == 6)
    rotations = library(k, budget["searches"][idx], sseed, stage)
    matrices, decisions, diagnostics, grams, gradient = {}, [], [], {}, {}
    for est in a.h:
        inv = state.inverse[est]
        naive, cross, info = cluster_reliability(a.h[est], b.h[est], inv, rng, budget["boot"])
        # Avoid benchmarking a different functional at validation time by freezing all basis/Gram/nuisance.
        val_energies = []
        for part in (va, vd):
            aa, bb = np.array_split(part.h[est], 2)
            val_energies.append({
                "square": energy(whiten(inv, part.h[est].mean(axis=0))),
                "cross": energy(whiten(inv, aa.mean(axis=0)), whiten(inv, bb.mean(axis=0))),
            })
        grams[est] = ({"square": naive, "cross": cross}, *val_energies)
        matrices[f"{est}__square"] = naive
        matrices[f"{est}__cross"] = cross
        matrices[f"{est}__signed"] = whiten(inv, np.concatenate((a.h[est], b.h[est])).mean(axis=0))
        matrices[f"{est}__signed_vald"] = whiten(inv, vd.h[est].mean(axis=0))
        if est in a.g:
            gradient[est] = tuple(energy(whiten(inv, g)) for g in (
                np.concatenate((a.g[est], b.g[est])).mean(0), va.g[est].mean(0), vd.g[est].mean(0)))
        diagnostics.append(dict(estimator=est, estimand=MEASURES[est], **state.diagnostics[est], **info,
                                probes_train=a.diagnostics.get(est, {}), probes_val_a=va.diagnostics.get(est, {}),
                                probes_val_d=vd.diagnostics.get(est, {})))
    proposals = {}
    for est, correction, rule in RULES:
        key = "__".join((est, correction, rule))
        grads = gradient.get(est, (None, None, None))
        obj, obj_a, obj_d = [Objective(g[correction], rule, grad) for g, grad in zip(grams[est], grads)]
        desc, finalists = search(obj, rotations, budget["refine"][idx], stage)
        row = dict(config=key, estimator=est, correction=correction, metric=rule, **desc)
        if finalists is not None:
            best = finalists[desc["best"]]
            scores_d = obj_d(finalists)
            scores_a = obj_a(rotations)
            i = int(np.argmin(scores_d)) if np.isfinite(scores_d).all() else None
            matrices[f"{key}__finalists"] = finalists
            matrices[f"{key}__R"] = best
            row["orthogonality"] = float(np.linalg.norm(best @ best.T - np.eye(k)))
            quality_a = (np.median(scores_a) - obj_a(best)) / max(float(np.ptp(scores_a)), 1e-12)
            if np.isfinite(quality_a):
                row["val_a_gain"] = float(quality_a)
            if i is not None:
                matrices[f"{key}__DEP"] = finalists[i]
                row.update(val_d_best=i, val_d_losses=scores_d.tolist(),
                           val_d_shift=aligned_distance(best, finalists[i]))
            if row["orthogonality"] >= 1e-8:
                raise ValueError("Nonorthogonal candidate")
            means = matrices[f"{est}__signed"]
            diag = np.diagonal(best @ means @ best.T, axis1=-2, axis2=-1)
            row["min_pair_separation"] = float(min(np.sum((diag[:, i] - diag[:, j])**2)
                                                   for i in range(k) for j in range(i + 1, k)))
        decisions.append(row)
    npz_save(output / "rotations_and_moments.npz", compress=True, **matrices)
    json_save(output / "blind.json", dict(stage=stage, frame=frame, seed=seed, search_seed=sseed, track="D",
              channel="p" if obs.kind == "binary" else "mean_noisy_logit", train_nuisance=len(nuisance),
              train_left=len(left), train_right=len(right), val_a=len(obs.val_a), val_d=len(obs.val_d),
              fixed_bank=obs.bank, diagnostics=diagnostics, candidates=decisions, seconds=perf_counter() - begin))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("digest")
    p.add_argument("output", type=Path)
    p.add_argument("frame")
    p.add_argument("stage")
    p.add_argument("seed", type=int)
    p.add_argument("sseed", type=int)
    solve(**vars(p.parse_args()))
