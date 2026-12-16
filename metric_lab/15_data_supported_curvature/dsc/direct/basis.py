"""Analytic test functions and finite-subspace Hessian energy."""
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from scipy.special import betaln
from scipy.spatial.distance import cdist


def outer(x, y):
    return x[..., :, None] * y[..., None, :]


def invsqrt(gram, rtol=1e-8):
    eig, vec = np.linalg.eigh((gram + gram.T) / 2)
    good = eig > max(eig[-1], 0) * rtol
    if not good.any():
        raise ValueError("Zero basis Gram")
    return (vec[:, good] / np.sqrt(eig[good])).T, int(good.sum()), float(eig[-1] / eig[good][0])


def monomials(v, degree=3):
    """Complete polynomial basis and exact first and second V derivatives."""
    n, k = v.shape
    indices = [idx for d in range(degree + 1) for idx in combinations_with_replacement(range(k), d)]
    p = np.ones((n, len(indices)))
    g = np.zeros((n, len(indices), k))
    h = np.zeros((n, len(indices), k, k))
    for j, index in enumerate(indices):
        p[:, j] = v[:, index].prod(axis=1)
        for a, ia in enumerate(index):
            rest = index[:a] + index[a + 1:]
            g[:, j, ia] += v[:, rest].prod(axis=1)
            for b, ib in enumerate(rest):
                other = rest[:b] + rest[b + 1:]
                h[:, j, ia, ib] += v[:, other].prod(axis=1)
    return p, g, h


def weights(v):
    """1, all linear contrasts, and one radial quadratic contrast."""
    n, k = v.shape
    value = np.column_stack((np.ones(n), v, np.sum(v * v, axis=1) / k))
    grad = np.zeros((n, k + 2, k))
    grad[:, 1:-1] = np.eye(k)
    grad[:, -1] = 2 * v / k
    hess = np.zeros((n, k + 2, k, k))
    hess[:, -1] = 2 * np.eye(k) / k
    return value, grad, hess


@dataclass(frozen=True)
class StimulusBasis:
    center: np.ndarray
    scale: np.ndarray
    axis: np.ndarray
    cuts: np.ndarray

    @classmethod
    def fit(cls, x):
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1
        u = (x - center) / scale
        _, axes = np.linalg.eigh(u.T @ u)
        axis = axes[:, -1]
        axis *= np.sign(axis[np.argmax(np.abs(axis))])
        cuts = np.quantile(u @ axis, (.25, .5, .75))
        return cls(center, scale, axis, cuts)

    def transform(self, x):
        return (x - self.center) / self.scale

    def evaluate(self, x):
        xs = self.transform(x)
        groups = self.groups(x)
        return np.concatenate((np.ones((*xs.shape[:-1], 1)), xs, groups[..., 1:]), axis=-1)

    def groups(self, x):
        return np.eye(4)[np.searchsorted(self.cuts, self.transform(x) @ self.axis)]


@dataclass(frozen=True)
class CompactBasis:
    centers: np.ndarray
    radii: np.ndarray

    @classmethod
    def fit(cls, u, rng, centers, neighbors):
        selected = u[rng.choice(len(u), size=min(centers, len(u)), replace=False)]
        d = cdist(selected, u)
        rank = min(neighbors, len(u) - 1)
        radii = np.partition(d, rank, axis=1)[:, rank] * 1.25
        if np.any(radii < 1e-8):
            raise ValueError("Insufficient compact support radius")
        return cls(selected, radii)

    def derivatives(self, u):
        k = u.shape[-1]
        offset = (u[:, None] - self.centers) / self.radii[:, None]
        s = np.maximum(1 - np.sum(offset * offset, axis=-1), 0)
        log_normalizer = k * np.log(self.radii) + k / 2 * np.log(np.pi) + betaln(k / 2, 5)
        from scipy.special import gammaln
        log_normalizer -= gammaln(k / 2)
        norm = np.exp(-log_normalizer)
        value = norm * s**4
        grad = (-8 * norm * s**3 / self.radii)[..., None] * offset
        hess = (norm / self.radii**2)[..., None, None] * (
            48 * s[..., None, None]**2 * outer(offset, offset)
            - 8 * s[..., None, None]**3 * np.eye(k))
        return value, grad, hess

    def gram(self, rng, draws=8192):
        m, k = self.centers.shape
        idx = rng.integers(m, size=draws)
        angles = rng.normal(size=(draws, k))
        angles /= np.linalg.norm(angles, axis=1, keepdims=True)
        radii = self.radii[idx] * np.sqrt(rng.beta(k / 2, 5, size=draws))
        samples = self.centers[idx] + angles * radii[:, None]
        values = self.derivatives(samples)[0]
        features = values / values.mean(axis=1, keepdims=True)
        return features.T @ features / draws
