"""Subject-level and joint observed-point support diagnostics."""
import numpy as np
from scipy.spatial.distance import cdist

from .numerics import stencil


KGRID = (32, 64, 128, 256, 512, 1024)


def split_ids(obs, tag):
    return {"train": obs.train, "val_a": obs.val_a, "val_d": obs.val_d}[tag]


def actual_x(obs, sub, pos):
    return obs.x[pos] if obs.bank else obs.x[obs.starts[sub] + pos]


def supports(obs, tag, seed=31, anchors=32):
    subjects = split_ids(obs, tag)
    rng = np.random.default_rng([seed, 152])
    idx = rng.choice(subjects, size=min(len(subjects), anchors), replace=False)
    reference = obs.v[obs.train]
    scale = float(np.sqrt(reference.var(0).mean()))
    if obs.bank:
        xs = obs.x
    else:
        xs = np.concatenate([x[t > 0] for _, x, _, t in obs.batches(obs.train[:256], 24, seed)])
    xscale = xs.std(axis=0)
    xscale[xscale <= 1e-8] = 1.
    delta = cdist(obs.v[idx] / scale, obs.v[subjects] / scale)
    distance, sx = [], []
    for a in idx:
        xpos = int(rng.integers(obs.counts[a]))
        x = actual_x(obs, a, xpos)
        sx.append(x)
        distance.append(xpos)
    return subjects, idx, np.asarray(distance), np.stack(sx), delta, scale, xscale


def pointcloud(obs, v0, x0, near, dv, radius, vscale, xscale, trials=4):
    z = (obs.v[near] - v0) / vscale
    if obs.bank:
        point = z
        rows = np.zeros(len(near), dtype=int)
        sub = near
        weight = np.maximum(1.5 - dv / radius, .01)**2
        xradius = 0.
    else:
        width = min(trials, int(obs.counts[near].min()))
        j = np.arange(int(obs.counts[near].max()))
        mask = j < obs.counts[near, None]
        xx = obs.x[obs.starts[near, None] + np.where(mask, j, 0)]
        xd = np.sum(((xx - x0) / xscale)**2, axis=-1)
        xd[~mask] = np.inf
        rows = np.argpartition(xd, width - 1, axis=1)[:, :width]
        extra = (obs.x[obs.starts[near, None] + rows] - x0) / xscale
        xradius = max(float(np.quantile(np.linalg.norm(extra, axis=-1), .8)), .03)
        wz = np.maximum(1.5 - dv / radius, .01)**2
        wx = np.exp(-.5 * np.sum((extra / xradius)**2, axis=-1))
        weight = (wz[:, None] * wx / width).reshape(-1)
        point = np.concatenate((np.broadcast_to(z[:, None], (*rows.shape, z.shape[-1])), extra), axis=-1)
        point = point.reshape(len(weight), -1)
        sub = np.repeat(near, width)
        rows = rows.reshape(-1)
    k = z.shape[1]
    dscale = np.r_[np.full(k, radius), np.full(point.shape[1] - k, xradius)]
    point /= dscale
    sw = np.bincount(np.searchsorted(np.sort(near), sub), weights=weight, minlength=len(near))
    ess = sw.sum()**2 / (sw @ sw)
    eig = np.linalg.eigvalsh((z * sw[np.searchsorted(np.sort(near), near), None]).T @ z / sw.sum())
    sided = np.minimum(np.max(z, axis=0), -np.min(z, axis=0)) / radius
    st, info = stencil(point, weight)
    strict = (st is not None and ess >= max(32, info["dimension"] * 1.25) and
              np.min(sided) >= .15 and (obs.bank or xradius <= 2) and eig[0] > 1e-4 * eig[-1])
    loose = st is not None and ess >= max(24, info["dimension"] * .75) and np.min(sided) >= .05
    if st is not None:
        derivative_scale = dscale * np.r_[np.full(k, vscale), xscale[:point.shape[1] - k]]
        st /= np.r_[derivative_scale, np.outer(derivative_scale, derivative_scale).ravel()]
    return sub, rows, st, dict(radius=float(radius * vscale), x_radius=xradius, ess=float(ess),
                                two_sided_min=float(np.min(sided)), v_cov_min_eig=float(eig[0]),
                                strict=bool(strict), loose=bool(loose), **info)


def grid(obs, tag, anchors):
    subjects, idx, positions, x0, dist, scale, xscale = supports(obs, tag, anchors=anchors)
    for m, a in enumerate(idx):
        order = np.argsort(dist[m], kind="stable")
        order = order[subjects[order] != a]
        candidates = []
        for size in KGRID:
            if size > len(order):
                continue
            chosen = order[:size]
            d = dist[m, chosen]
            radius = max(float(d[-1]), 1e-6)
            sub, rows, st, info = pointcloud(obs, obs.v[a], x0[m], subjects[chosen], d, radius, scale, xscale)
            candidates.append((sub, rows, st, dict(k_neighbors=size, **info)))
        yield a, int(positions[m]), x0[m], candidates


def coverage(obs, tag, anchors):
    records, neighbors = [], {}
    for a, pos, _, candidates in grid(obs, tag, anchors):
        for sub, rows, _, info in candidates:
            label = f"{tag}_{a}_{info['k_neighbors']}"
            neighbors[label] = np.column_stack((obs.subject_ids[sub], pos + rows if obs.bank else rows))
            records.append(dict(split=tag, anchor=int(obs.subject_ids[a]), anchor_trial=pos,
                                fixed_bank=obs.bank, **info))
    return records, neighbors
