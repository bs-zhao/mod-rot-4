"""Batched objectives and shared Haar starts followed by Givens refinement."""
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .direct.basis import outer


def aligned_distance(a, b):
    sim = np.abs(a @ b.T)
    row, col = linear_sum_assignment(-sim)
    return float(np.sqrt(max(0., 1 - sim[row, col].mean())))


def haar(k, count, seed):
    rng = np.random.default_rng([seed, 77, k])
    q, r = np.linalg.qr(rng.normal(size=(count, k, k)))
    return q * np.sign(np.diagonal(r, axis1=-2, axis2=-1))[:, None, :]


def signed_diag(q, gram):
    d = outer(q, q).reshape(*q.shape[:-2], q.shape[-1], -1)
    return np.einsum("...ia,ab,...ib->...i", d, gram, d, optimize=True)


class Objective:
    def __init__(self, gram, rule, gradient=None):
        self.gram = gram
        self.rule = rule
        self.norm = float(np.abs(np.linalg.eigvalsh(gram)).sum())
        self.gradient = gradient

    def __call__(self, rotation):
        if self.norm < 1e-16:
            return np.full(rotation.shape[:-2], np.nan)
        if self.rule in {"ajd", "interaction"}:
            diagonal = signed_diag(rotation, self.gram).sum(axis=-1) / self.norm
            return -diagonal if self.rule == "ajd" else diagonal
        k = rotation.shape[-1]
        features = np.einsum("...ai,...bj->...abij", rotation, rotation).reshape(
            *rotation.shape[:-2], k * k, k * k)
        eng = np.sum((features @ self.gram) * features, axis=-1) / self.norm
        # Caller only supplies nonnegative-energy Gram for these objectives.
        if np.any(eng < -1e-10):
            raise ValueError("Negative energy in nonlinear objective")
        eng = np.maximum(eng, 0)
        if self.rule == "lq":
            return np.sqrt(eng).sum(axis=-1)
        out = -np.expm1(-eng / .03).sum(axis=-1)
        if self.rule == "sl0_gradient":
            if self.gradient is None:
                raise ValueError("Gradient Gram missing")
            total = float(np.trace(self.gradient))
            if total > 1e-16:
                g = np.sum((rotation @ self.gradient) * rotation, axis=-1) / total
                out = out / (k * k) - np.expm1(-np.maximum(g, 0) / .03).sum(axis=-1) / k
        return out


def plane(q, a, b, theta):
    theta = np.asarray(theta)
    grid = np.broadcast_to(q, (len(theta), *q.shape)).copy()
    cos, sin = np.cos(theta)[:, None], np.sin(theta)[:, None]
    grid[:, a] = cos * q[a] - sin * q[b]
    grid[:, b] = sin * q[a] + cos * q[b]
    return grid


def search(loss, rotations, refined, stage):
    values = loss(rotations)
    if not np.isfinite(values).all():
        return {"status": "undefined", "evaluations": len(values)}, None
    order = np.argsort(values, kind="stable")
    spread = float(np.ptp(values))
    if spread <= 1e-10:
        return {"status": "flat", "evaluations": len(values), "probe_range": spread}, None
    keep = []
    for i in order:
        if all(aligned_distance(rotations[i], rotations[j]) > .05 for j in keep):
            keep.append(i)
        if len(keep) == refined:
            break
    k = rotations.shape[-1]
    finalists, losses, trace = [], [], []
    evals = len(values)
    spans = (45, 15, 5, 1.5, .5) if k > 2 else ((.25, .05) if stage == "C" else (1., .1))
    steps = np.linspace(-1, 1, 13)
    for i in keep:
        q, f = rotations[i], values[i]
        path = [float(f)]
        for span in spans:
            for _ in range(4 if stage == "C" else 2):
                before = f
                for a, b in combinations(range(k), 2):
                    candidates = plane(q, a, b, np.deg2rad(span) * steps)
                    scores = loss(candidates)
                    j = int(np.argmin(scores))
                    evals += len(scores)
                    if scores[j] < f - 1e-12:
                        q, f = candidates[j], scores[j]
                path.append(float(f))
                if before - f < 1e-10:
                    break
        finalists.append(q)
        losses.append(float(f))
        trace.append(path)
    best = int(np.argmin(losses))
    best_q = finalists[best]
    near = [r for r, value in zip(finalists, losses) if value - losses[best] < 1e-3 * spread]
    eps = np.deg2rad(.25)
    local = [(float(loss(plane(best_q, a, b, [-eps, eps])).sum()) - 2 * losses[best]) / eps**2
             for a, b in combinations(range(k), 2)]
    return dict(status="ok", evaluations=evals, probe_range=spread, best=best, losses=losses,
                trace=trace, near_optimum_dispersion=max(aligned_distance(best_q, r) for r in near),
                min_local_curvature=float(min(local))), np.stack(finalists)


def library(k, cap, seed, stage):
    if k == 2:
        return plane(np.eye(2), 0, 1, np.linspace(0, np.pi / 2, 3601 if stage == "C" else 901))
    return np.concatenate((np.eye(k)[None], haar(k, cap, seed)))
