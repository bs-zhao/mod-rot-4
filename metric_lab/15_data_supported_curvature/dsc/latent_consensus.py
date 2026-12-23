"""Constrain weak curvature rotation to a neighborhood of a latent-only fit."""
import numpy as np
from scipy.special import expit

from .direct.moments import energy
from .search import Objective, library


def kurtosis(v):
    centered = v - v.mean(0)
    radius = np.linalg.norm(centered, axis=1)
    trimmed = centered[radius <= np.quantile(radius, .99)]
    trimmed -= trimmed.mean(0)
    k = trimmed.shape[-1]
    cov = trimmed.T @ trimmed / len(trimmed)
    co = np.einsum("ni,nj,nk,nl->ijkl", trimmed, trimmed, trimmed, trimmed,
                   optimize=True).reshape(k * k, k * k) / len(trimmed)
    def loss(r):
        d = (r[..., :, :, None] * r[..., :, None, :]).reshape(*r.shape[:-2], k, k * k)
        q2 = np.sum((r @ cov) * r, axis=-1)
        q4 = np.sum((d @ co) * d, axis=-1)
        return -np.abs(q4 / np.maximum(q2**2, 1e-18) - 3).sum(axis=-1) / k
    return loss


def objectives(f, obs):
    k = obs.v.shape[-1]
    qs = library(k, 128 if k < 6 else 512, 31, "P1")
    families = ("compact", "stein", "gmm")
    out = []
    for count, ids in enumerate((obs.train, obs.val_d)):
        lat = kurtosis(obs.v[ids])
        probe = lat(qs)
        offset, scale = float(np.min(probe)), max(float(np.ptp(probe)), 1e-10)
        gram = {name: f[name + "__square"] if count == 0 else energy(f[name + "__signed_vald"])
                for name in families}
        choices = {"latent_only": lambda metric, lat=lat: lat}
        for method, subset in (("compact", ("compact",)), ("ensemble", families)):
            for tolerance in (.03, .10):
                def build(metric, subset=subset, tolerance=tolerance, gram=gram, lat=lat, offset=offset, scale=scale):
                    aux = [Objective(gram[name], metric) for name in subset]
                    base = [o(qs) for o in aux]
                    center = np.array([np.median(b) for b in base])
                    span = np.maximum(np.array([np.ptp(b) for b in base]), 1e-10)
                    def loss(r):
                        regret = (lat(r) - offset) / scale
                        curve = np.mean((np.stack([o(r) for o in aux], axis=-1) - center) / span, axis=-1)
                        return np.where(regret <= tolerance, expit(curve), 1 + regret - tolerance)
                    return loss
                choices[f"{method}_{tolerance:.2f}"] = build
        out.append(choices)
    return tuple(out)
