"""Smooth polynomial proxies and blind paired-loss constraints for DSC-D."""
from itertools import combinations_with_replacement
from math import factorial

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def exponents(dimension, degree):
    indices = [idx for p in range(degree + 1) for idx in combinations_with_replacement(range(dimension), p)]
    return np.array([np.bincount(idx, minlength=dimension) if idx else np.zeros(dimension, int) for idx in indices])


def derivative_design(z, x, terms_z, terms_x, derivative):
    active = np.all(terms_z >= derivative, axis=1)
    values = np.zeros((len(z), len(terms_z)))
    diff = terms_z[active] - derivative
    coeff = np.array([np.prod([factorial(j) / factorial(k) for j, k in zip(tuple(a), tuple(b))])
                      for a, b in zip(terms_z[active], diff)])
    # Precomputed powers avoid a three-dimensional observation/basis/coordinate temporary.
    result = np.broadcast_to(coeff, (len(z), len(coeff))).copy()
    for j in range(z.shape[1]):
        result *= np.power(z[:, j, None], diff[None, :, j])
    for j in range(x.shape[1]):
        result *= np.power(x[:, j, None], terms_x[None, active, j])
    values[:, active] = result
    return values


def train_sample(obs, decoder, ids, cap, seed):
    vv, xx, yy, ww, group = [], [], [], [], []
    start = 0
    for v, x, y, t in obs.batches(ids, cap, seed):
        valid = t > 0
        vv.append(np.broadcast_to(v[:, None], (*t.shape, v.shape[-1]))[valid])
        xx.append(x[valid])
        yy.append(y[valid])
        ww.append(t[valid] / len(ids))
        group.append(np.broadcast_to((start + np.arange(len(v)))[:, None], t.shape)[valid])
        start += len(v)
    v, x, y, w, grp = (np.concatenate(a) for a in (vv, xx, yy, ww, group))
    return v, x, y, w, grp, decoder.logits(v, x)


def constrained_proxies(obs, decoder, seed=31, cap=32):
    rng = np.random.default_rng([seed, 159])
    tr_ids = rng.permutation(obs.train)[:512]
    tr, va, vd = [train_sample(obs, decoder, ids, cap, seed) for ids in (tr_ids, obs.val_a, obs.val_d)]
    vz, xx, _, _, _, base = tr
    center = vz.mean(0)
    scale = max(np.sqrt(vz.var(0).mean()), 1e-12)
    xcenter, xscale = xx.mean(0), np.maximum(xx.std(0), 1e-8)
    k, p = len(center), len(xcenter)
    poly_z = exponents(k, 4)
    # Degree-1 V-by-X interactions overlay the complete quartic latent basis.
    z = np.vstack((poly_z, np.tile(exponents(k, 1), (p, 1))))
    x = np.vstack((np.zeros((len(poly_z), p), int), np.repeat(np.eye(p, dtype=int), k + 1, axis=0)))
    def rescale(sample):
        return (sample[0] - center) / scale, (sample[1] - xcenter) / xscale
    def design(sample):
        a, b = rescale(sample)
        return derivative_design(a, b, z, x, np.zeros(k, int))
    T, A, D = [design(sample) for sample in (tr, va, vd)]
    _, _, y, w, _, yd = tr
    gram = T.T @ (T * w[:, None])
    reg = np.diag(np.maximum(np.diag(gram), 1e-8))
    sd = max(float(base.std()), 1e-6)
    roughness = {}
    subset = rng.choice(len(vz), 256, replace=False)
    vz0, x0 = rescale(tr)
    for m in (2, 3, 4):
        mat = np.zeros_like(gram)
        for alpha in exponents(k, m):
            if alpha.sum() != m:
                continue
            d = derivative_design(vz0[subset], x0[subset], z, x, alpha)
            multiplicity = factorial(m) / np.prod([factorial(j) for j in alpha])
            mat += multiplicity * d.T @ d / len(subset)
        roughness[m] = mat / sd**2
    def loss(q, r):
        return (q - r)**2 if decoder.continuous else (np.logaddexp(0, q) - r * q)
    def summarize(data, pred, boot):
        q, t, grp = data[5], data[2], data[4]
        mass = np.bincount(grp)
        baseline = np.bincount(grp, weights=loss(q, t)) / mass
        diff = np.bincount(grp, weights=loss(pred, t) - loss(q, t)) / mass
        out = diff[boot].mean(1)
        return dict(baseline=float(baseline.mean()), delta=float(diff.mean()),
                    upper95=float(np.quantile(out, .95)), rms_distill=float(np.sqrt(np.sum(data[3] * (pred - q)**2))),
                    brier=None if decoder.continuous else float(np.sum(data[3] * (expit(pred) - t)**2)))
    boots = [rng.integers(len(s), size=(199, len(s))) for s in (obs.val_a, obs.val_d)]
    candidates, configs = {}, []
    rhs_distill = T.T @ (w * yd)
    rhs_y = T.T @ (w * y)
    for name, mixing in (("P1", 1.), ("P2", 0.), ("P3", .5)):
        beta = np.linalg.solve(gram + 1e-5 * reg, rhs_distill)
        for order, q in roughness.items():
            for lam in (0., 1e-4, .01, 1.):
                penalty = 1e-5 * reg + lam * q
                converged = True
                if decoder.continuous or mixing == 1:
                    beta = np.linalg.solve(gram + penalty, mixing * rhs_distill + (1 - mixing) * rhs_y)
                else:
                    def fg(b):
                        eta = T @ b
                        err = eta - yd
                        ll = (1 - mixing) * (np.logaddexp(0, eta) - y * eta) + mixing * .5 * err**2
                        db = T.T @ (w * ((1 - mixing) * (expit(eta) - y) + mixing * err)) + penalty @ b
                        return float(w @ ll + .5 * b @ penalty @ b), db
                    opt = minimize(fg, beta, jac=True, method="L-BFGS-B", options=dict(maxiter=120, ftol=1e-8))
                    beta = opt.x
                    converged = bool(opt.success)
                a, d = [summarize(data, design0 @ beta, boot) for data, design0, boot in zip((va, vd), (A, D), boots)]
                def feasible(s):
                    return s["upper95"] <= max(1e-4, .005 * abs(s["baseline"])) and (
                        name != "P1" or s["rms_distill"] <= .1 * sd)
                key = f"{name}_{order}_{lam}"
                configs.append(dict(key=key, track=name, derivative_order=order, penalty=lam,
                                    roughness=float(beta @ q @ beta), optimized=converged,
                                    val_a=feasible(a) and converged, val_d=feasible(d), val_a_stats=a, val_d_stats=d))
                candidates[key] = beta
    def curvatures(sample, beta):
        sub = rng.choice(len(sample[0]), size=1024, replace=False)
        a, b = rescale(sample)
        a, b = a[sub], b[sub]
        eta = derivative_design(a, b, z, x, np.zeros(k, int)) @ beta
        grad = np.column_stack([derivative_design(a, b, z, x, alpha) @ beta for alpha in np.eye(k, dtype=int)]) / scale
        h = np.empty((len(a), k, k))
        for j, u in enumerate(np.eye(k, dtype=int)):
            for l, v in enumerate(np.eye(k, dtype=int)[:j + 1]):
                h[:, j, l] = h[:, l, j] = (derivative_design(a, b, z, x, u + v) @ beta) / scale**2
        if not decoder.continuous:
            p = expit(eta)
            h = (p * (1 - p))[:, None, None] * (h + (1 - 2 * p)[:, None, None]
                                                * grad[:, :, None] * grad[:, None, :])
        return h
    results = {}
    for name in ("P1", "P2", "P3"):
        for order in (2, 3, 4):
            feasible = [c for c in configs if c["track"] == name and c["derivative_order"] == order and c["val_a"]]
            if feasible:
                chosen = min(feasible, key=lambda c: (c["roughness"], c["penalty"]))
                chosen["selected"] = True
                beta = candidates[chosen["key"]]
                results[f"{name}_J{order}"] = (curvatures(tr, beta), curvatures(vd, beta) if chosen["val_d"] else None)
    return results, configs
