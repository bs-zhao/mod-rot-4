"""Frozen Lab 08/Lab 12 recovery rules, entered only after lock verification."""
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..common import locations, sha
from ..search import aligned_distance


def match(t, u):
    k = t.shape[1]
    signed = np.corrcoef(t.T, u.T)[:k, k:]
    absolute = np.abs(signed)
    if not np.isfinite(absolute).all():
        raise ValueError("Undefined TEST correlation")
    row, col = linear_sum_assignment(-absolute)
    assigned = absolute[row, col]
    off = np.ones((k, k), dtype=bool)
    off[row, col] = False
    return (dict(MCC=float(assigned.mean()), MCC_min=float(assigned.min()),
                 leak_mean=float(absolute[off].mean()), leak_max=float(absolute[off].max())),
            signed, absolute, col)


def evaluate_one(model, frame, source_root, source_row, archive, selected=None):
    source, truth = locations(source_root, model)
    if sha(source) != source_row["source_sha"]:
        raise ValueError("Evaluation Z payload changed")
    with np.load(source, allow_pickle=False) as f:
        z, split = f["z"], f["split_test"]
    with np.load(truth, allow_pickle=False) as f:
        if not np.array_equal(split, f["test"]):
            raise ValueError("TEST IDs differ")
        t, star, center = f["T"][split], f[f"{frame}|R_star"], f[f"{frame}|z_center"]
        if frame == "s9_2":
            zm, zs = f[f"{frame}|z_mean"], f[f"{frame}|z_std"]
            if not (np.allclose(zm, z.mean(0), rtol=1e-8, atol=1e-10)
                    and np.allclose(zs, z.std(0), rtol=1e-8, atol=1e-10)):
                raise ValueError("Historical frame scaler differs")
            v = (z[split] - zm) / zs
        else:
            v = z[split]
    supervised = match(t, (v - center) @ star.T)[0]
    threshold = .2 if model.removesuffix("L") in {"C1", "C2", "C3", "A2", "A6", "A9"} else .3
    results, matrices = [], {}
    with np.load(archive, allow_pickle=False) as data:
        for name in data.files:
            config, mode = name.rsplit("__", 1)
            if mode not in {"R", "DEP"} or (selected and config != selected):
                continue
            r = data[name]
            if np.linalg.norm(r @ r.T - np.eye(len(r))) >= 1e-8:
                raise ValueError("Candidate violates orthogonality")
            stat, signed, absolute, perm = match(t, v @ r.T)
            gap = supervised["MCC"] - stat["MCC"]
            guard = stat["MCC"] >= supervised["MCC"] - .05
            results.append(dict(config=config, mode="train" if mode == "R" else "validation_d",
                                status="ok", **stat, supervised_MCC=supervised["MCC"],
                                supervised_leak_max=supervised["leak_max"], MCC_gap=gap, threshold=threshold,
                                passed=bool(guard and stat["leak_max"] < threshold),
                                pass_leak20=bool(guard and stat["leak_max"] < .2),
                                pass_leak30=bool(guard and stat["leak_max"] < .3),
                                dist_to_Rstar=aligned_distance(r, star)))
            matrices[name + "__signed_UT"] = signed
            matrices[name + "__absolute_UT"] = absolute
            matrices[name + "__matching"] = perm
    return results, matrices, sha(truth)
