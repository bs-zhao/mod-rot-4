"""Conditional Gaussian and Gaussian-mixture scores, fitted without Y."""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .basis import outer


@dataclass(frozen=True)
class Gaussian:
    mean: np.ndarray
    precision: np.ndarray
    log_norm: float

    @classmethod
    def fit(cls, x, weights):
        weights = weights / weights.sum()
        mean = weights @ x
        dx = x - mean
        cov = dx.T @ (dx * weights[:, None])
        ridge = max(np.trace(cov) / len(mean) * 1e-5, 1e-8)
        cov += ridge * np.eye(len(mean))
        return cls(mean, np.linalg.inv(cov), -.5 * (len(mean) * np.log(2 * np.pi) + np.linalg.slogdet(cov)[1]))

    def log_density(self, x):
        delta = x - self.mean
        return self.log_norm - .5 * np.sum((delta @ self.precision) * delta, axis=-1)

    def marginal(self, k):
        cov = np.linalg.inv(self.precision)[k:, k:]
        return Gaussian(self.mean[k:], np.linalg.inv(cov), -.5 * (len(cov) * np.log(2 * np.pi)
                                                               + np.linalg.slogdet(cov)[1]))


@dataclass(frozen=True)
class Mixture:
    gaussians: tuple
    log_weights: np.ndarray
    k: int
    marginals: tuple

    @classmethod
    def fit(cls, u, x, components, rng):
        samples = u if x is None else np.column_stack((u, x))
        n = len(samples)
        weight = np.full(components, 1 / components)
        radius = np.sum((samples[:, None] - samples[rng.choice(n, components, replace=False)])**2, axis=2)
        responsibilities = (np.argmin(radius, axis=1)[:, None] == np.arange(components)).astype(float) + .001
        previous = -np.inf
        for _ in range(1 if components == 1 else 30):
            weight = responsibilities.mean(axis=0)
            weight /= weight.sum()
            gs = tuple(Gaussian.fit(samples, w) for w in responsibilities.T)
            lp = np.column_stack([g.log_density(samples) for g in gs]) + np.log(weight)
            norm = logsumexp(lp, axis=1)
            responsibilities = np.maximum(np.exp(lp - norm[:, None]), 1e-12)
            if norm.mean() - previous < 1e-5:
                break
            previous = norm.mean()
        k = u.shape[1]
        return cls(gs, np.log(weight), k, tuple(g.marginal(k) for g in gs) if x is not None else ())

    def evaluate(self, u, x=None, *, derivatives=True):
        data = u if not self.marginals else np.concatenate((u, x), axis=-1)
        lp = np.stack([g.log_density(data) for g in self.gaussians], axis=-1) + self.log_weights
        normalizer = logsumexp(lp, axis=-1)
        conditional = normalizer
        if self.marginals:
            lx = np.stack([g.log_density(x) for g in self.marginals], axis=-1) + self.log_weights
            conditional = normalizer - logsumexp(lx, axis=-1)
        if not derivatives:
            return conditional
        score = np.zeros_like(u)
        second = np.zeros((*u.shape, self.k))
        for j, g in enumerate(self.gaussians):
            posterior = np.exp(lp[..., j] - normalizer)
            s = (g.mean - data) @ g.precision[:, :self.k]
            score += posterior[..., None] * s
            second += posterior[..., None, None] * (outer(s, s) - g.precision[:self.k, :self.k])
        return conditional, score, second


def stein_weights(phi, grad, hess, s, second):
    """Evaluate H(q phi)/q with arbitrary broadcast-compatible leading axes."""
    return phi[..., None, None] * second + outer(grad, s) + outer(s, grad) + hess
