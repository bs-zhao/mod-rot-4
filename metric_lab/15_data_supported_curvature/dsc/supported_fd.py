"""Directional finite contrasts using data-supported endpoints."""
from itertools import combinations

import numpy as np

from .direct.basis import outer


def adaptive_contrasts(decoder, v, x, neighbor_v, neighbor_x, radius, x_scale, rng):
    k = len(v)
    eye = np.eye(k)
    combinations0 = [(eye[i] + eye[j]) / np.sqrt(2) for i, j in combinations(range(k), 2)]
    extra = rng.normal(size=(2 * k, k))
    extra /= np.linalg.norm(extra, axis=1, keepdims=True)
    directions = np.vstack((eye, np.asarray(combinations0), extra))
    dl = neighbor_v - v
    good_x = np.ones(len(dl), dtype=bool) if neighbor_x is None else (
        np.linalg.norm((neighbor_x - x) / x_scale, axis=1) <= 1.5)
    dl = dl[good_x]
    coords, steps = [], []
    need = k * (k + 1) // 2
    for d in directions:
        for scale in (.25, .5, .75):
            h = radius * scale
            if h <= 1e-12:
                continue
            dist_plus = np.linalg.norm(dl - h * d, axis=1)
            dist_minus = np.linalg.norm(dl + h * d, axis=1)
            # At least two observed neighbors per endpoint within the local V tolerance.
            if np.sum(dist_plus < .75 * h) >= 2 and np.sum(dist_minus < .75 * h) >= 2:
                coords.append(d)
                steps.append(h)
                break
    if len(coords) < need:
        return None, dict(status="directional_coverage", valid_directions=len(coords), needed=need)
    dirs, steps = np.asarray(coords), np.asarray(steps)
    dv = steps[:, None] * dirs
    points = np.vstack((v, v + dv, v - dv))
    f = decoder.values(points, np.broadcast_to(x, (len(points), len(x))))
    plus, minus = np.split(f[1:], 2)
    observed = (plus + minus - 2 * f[0]) / steps**2
    tensors = outer(dirs, dirs)
    indices = list(combinations(range(k), 2))
    design = np.column_stack((np.diagonal(tensors, axis1=-2, axis2=-1),
                              *(np.sqrt(2) * tensors[:, i, j] for i, j in indices)))
    values, _, rank, sv = np.linalg.lstsq(design, observed, rcond=1e-6)
    if rank != need:
        return None, dict(status="directional_rank", rank=int(rank), valid_directions=len(coords), needed=need)
    hess = np.diag(values[:k])
    for value, (i, j) in zip(values[k:], indices):
        hess[i, j] = hess[j, i] = value / np.sqrt(2)
    residual = float(np.linalg.norm(design @ values - observed) / max(np.linalg.norm(observed), 1e-12))
    info = dict(valid_directions=len(coords), min_step=float(steps.min()), max_step=float(steps.max()),
                directional_residual=residual, direction_condition=float(sv[0] / sv[-1]))
    if residual > .15:
        return None, dict(status="incompatible_directional_scales", **info)
    return hess, info
