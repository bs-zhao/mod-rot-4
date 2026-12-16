"""F-only numerical derivatives on the original-frame, real-data support."""
import numpy as np

from .numerics import normal_projection, smooth_hessian, stencil
from .support import actual_x, grid, split_ids
from .supported_fd import adaptive_contrasts


def fd_hessian(decoder, v, x, step):
    k = len(v)
    directions = list(np.eye(k))
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    directions.extend((np.eye(k)[a] + np.eye(k)[b]) / np.sqrt(2) for a, b in pairs)
    d = np.asarray(directions) * step
    points = np.concatenate((v[None], v + d, v - d))
    value = decoder.values(points, np.broadcast_to(x, (len(points), len(x))))
    plus, minus = np.split(value[1:], 2)
    h = (plus + minus - 2 * value[0]) / step**2
    out = np.diag(h[:k])
    for m, (a, b) in enumerate(pairs):
        out[a, b] = out[b, a] = h[k + m] - .5 * (out[a, a] + out[b, b])
    return out


def blocks(decoder, obs, split, anchors=16, seed=31):
    pooled = np.sqrt(obs.v[obs.train].var(0).mean())
    k = obs.v.shape[1]
    rng = np.random.default_rng([seed, 153])
    records, pieces, coords = [], {}, {}
    sx = np.maximum(obs.x[::251].std(0), .02)
    for a, pos, x, candidates in grid(obs, split, anchors):
        v = obs.v[a]
        g, h = decoder.derivatives(v[None], x[None])
        target = h[0, :k, :k]
        def add(method, curv, **stat):
            records.append(dict(split=split, anchor=int(obs.subject_ids[a]), trial=pos, method=method,
                                relative_error=float(np.linalg.norm(curv - target) / max(np.linalg.norm(target), 1e-12)),
                                **stat))
            pieces.setdefault(method, []).append(curv)
            coords.setdefault(method, []).append(int(obs.subject_ids[a]))
        add("AD", target)
        for i, ratio in enumerate((.5, 1., 1.5)):
            add(f"FD_{i}", fd_hessian(decoder, v, x, ratio * pooled), radius=float(ratio * pooled))
        tried = set()
        for rank_mode in ("strict", "loose"):
            valid = [(s, p, st, info) for s, p, st, info in candidates if info[rank_mode]]
            if not valid:
                records.append(dict(split=split, anchor=int(obs.subject_ids[a]), trial=pos, method=f"mesh_{rank_mode}",
                                    status="insufficient_support"))
                continue
            sub, rows, st, info = valid[0]
            p = np.full(len(sub), pos, dtype=int) if obs.bank else rows
            stimuli = actual_x(obs, sub, p)
            w = obs.v[sub]
            f = decoder.values(w, stimuli)
            dim = k if obs.bank else k + len(x)
            estimate = (f @ st)[dim:].reshape(dim, dim)[:k, :k]
            add(f"mesh_{rank_mode}", estimate, **info)
            if rank_mode == "strict":
                ah, ad = adaptive_contrasts(decoder, v, x, w, None if obs.bank else stimuli,
                                            info["radius"], sx, rng)
                if ah is None:
                    records.append(dict(split=split, anchor=int(obs.subject_ids[a]), trial=pos,
                                        method="FD_supported", **ad))
                else:
                    add("FD_supported", ah, **ad)
                    add("AD_on_FD_support", target)
                add("AD_on_mesh_support", target)
                joint = (w - v) / info["radius"] if obs.bank else np.column_stack(
                    ((w - v) / info["radius"], (stimuli - x) / sx / max(info["x_radius"], .02)))
                st3, _ = stencil(joint, np.exp(-np.minimum(np.sum(joint**2, axis=1), 60)), degree=3)
                if st3 is not None:
                    cubic = (f @ st3)[dim:].reshape(dim, dim)[:k, :k] / info["radius"]**2
                    add("mesh_cubic", cubic, neighbors=info["k_neighbors"])
        radius = next((info["radius"] for _, _, _, info in candidates if info["strict"]), None)
        standard = rng.normal(size=(32, k))
        for i, ratio in enumerate((.1, .5)):
            sigma = ratio * pooled
            eps = standard * sigma
            eps = np.concatenate((eps, -eps))
            gd = decoder.derivatives(v + eps, np.broadcast_to(x, (len(eps), len(x))), only_gradient=True)[:, :k]
            hs = smooth_hessian(gd, eps, np.eye(k) * sigma**2)
            excursion = None if radius is None else float(np.mean(np.linalg.norm(eps, axis=1) > radius))
            add(f"SmoothHess_{i}", hs, sigma=float(sigma), v_radial_excursion_fraction=excursion)
        if radius is not None:
            ref = next(sub for sub, _, _, info in candidates if info["strict"])
            z0 = obs.v[np.unique(ref)] - v
            eig, axes = np.linalg.eigh(z0.T @ z0 / len(z0))
            eigen = np.maximum(eig / max(eig.mean(), 1e-12), .05) * (.35 * radius / np.sqrt(k))**2
            eps0 = standard @ (axes * np.sqrt(eigen)).T
            eps0 = np.concatenate((eps0, -eps0))
            gd = decoder.derivatives(v + eps0, np.broadcast_to(x, (len(eps0), len(x))), only_gradient=True)[:, :k]
            cov = (axes * eigen) @ axes.T
            add("SmoothHess_local", smooth_hessian(gd, eps0, cov),
                v_radial_excursion_fraction=float(np.mean(np.linalg.norm(eps0, axis=1) > radius)))
    pieces["FD_avg"] = pieces["FD_0"] + pieces["FD_1"] + pieces["FD_2"]
    coords["FD_avg"] = coords["FD_0"] + coords["FD_1"] + coords["FD_2"]
    return {m: np.asarray(h) for m, h in pieces.items()}, records, coords


def geometry(decoder, obs, split, anchors=16, panel_size=16, seed=31):
    from scipy.spatial.distance import cdist
    eligible = split_ids(obs, split)
    rng = np.random.default_rng([seed, 157])
    ids = rng.choice(eligible, size=anchors, replace=False)
    k = obs.v.shape[1]
    if obs.bank:
        x = obs.x[rng.choice(len(obs.x), size=min(panel_size, len(obs.x)), replace=False)]
        masses = np.ones((len(ids), len(x)), dtype=bool)
    else:
        panel_ids = rng.choice(obs.train, size=panel_size, replace=False)
        x = actual_x(obs, panel_ids, np.array([rng.integers(obs.counts[i]) for i in panel_ids]))
        xs = np.concatenate([arr[t > 0] for _, arr, _, t in obs.batches(obs.train[:128], 16, seed)])
        scale = np.maximum(xs.std(0), .02)
        masses = []
        for i in ids:
            near = eligible[np.argsort(np.linalg.norm(obs.v[eligible] - obs.v[i], axis=1))[1:65]]
            positions = np.stack([rng.choice(obs.counts[j], size=96, replace=False) for j in near])
            trial = actual_x(obs, near[:, None], positions)
            nearest = cdist(x / scale, trial.reshape(-1, len(scale)) / scale).reshape(len(x), len(near), -1).min(axis=2)
            masses.append(np.mean(nearest < 1.5, axis=1) >= .5)
        masses = np.stack(masses)
    valid = masses.all(axis=0)
    metadata = [dict(split=split, common_panel_size=int(valid.sum()), panel_size=len(x),
                     status="support_too_small" if valid.sum() <= k else "ok")]
    if valid.sum() <= k:
        return {}, metadata
    x = x[valid]
    v = np.repeat(obs.v[ids], len(x), axis=0)
    g, h = decoder.derivatives(v, np.tile(x, (len(ids), 1)))
    h = h[:, :k, :k].reshape(len(ids), len(x), k, k)
    g = g[:, :k].reshape(len(ids), len(x), k)
    response_mass = np.full(len(x), 1 / len(x))
    result = {"total": h.reshape(-1, k, k)}
    for threshold in (1e-6, 1e-4, .01):
        normal, tangent = [], []
        for ident, a, b in zip(ids, g, h):
            n, t, info = normal_projection(a, b, response_mass, threshold=threshold)
            metadata.append(dict(split=split, anchor=int(obs.subject_ids[ident]), threshold=threshold, **info))
            if n is not None:
                normal.append(n)
                tangent.append(t)
        if len(normal) == len(ids):
            result[f"normal_{threshold}"] = np.concatenate(normal)
            result[f"tangent_{threshold}"] = np.concatenate(tangent)
    return result, metadata
