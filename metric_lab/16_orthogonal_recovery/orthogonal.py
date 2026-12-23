"""Supervised O(k) witnesses and objective-independent empirical upper bounds."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize


PAD = 1e-9


@dataclass(frozen=True)
class Moments:
    cov: np.ndarray
    cross: np.ndarray
    projected: np.ndarray
    condition: float

    @classmethod
    def from_data(cls, t, v):
        n, k = v.shape
        v = v - v.mean(axis=0)
        v /= np.sqrt(np.mean(v * v))
        t = (t - t.mean(axis=0)) / t.std(axis=0)
        u, s, _ = np.linalg.svd(v, full_matrices=False)
        if (not np.isfinite(t).all()) or s[-1] <= s[0] * 1e-10:
            raise ValueError("Degenerate frozen T or V")
        return cls(v.T @ v / n, t.T @ v / n, t.T @ u / np.sqrt(n), float(s[0] / s[-1]))

    def correlation(self, rotation):
        vr = rotation @ self.cov
        denom = np.sqrt(np.sum(vr * rotation, axis=-1))
        return (self.cross @ rotation.swapaxes(-2, -1)) / denom[..., None, :]

    def derivative(self, r):
        vs = r @ self.cov
        den = np.sqrt(np.sum(vs * r, axis=-1))
        numerator = self.cross @ r.T
        c = numerator / den
        gradient = self.cross[:, None, :] / den[None, :, None] - (
            numerator[:, :, None] * vs[None, :, :] / den[None, :, None]**3)
        return c, gradient


def readout(c):
    t, u = linear_sum_assignment(-np.abs(c))
    mask = np.ones(c.shape, dtype=bool)
    mask[t, u] = False
    matched = np.abs(c[t, u])
    return float(matched.mean()), float(np.abs(c[mask]).max()), u


def aligned(moment, rotation):
    c = moment.correlation(rotation)
    _, _, perm = readout(c)
    r = rotation[perm].copy()
    signs = np.where(c[np.arange(len(r)), perm] < 0., -1., 1.)
    return r * signs[:, None]


def polar(r):
    u, _, vt = np.linalg.svd(r)
    return u @ vt


def batch_readout(c):
    # k<=6. Compute the exact optimal assignment for each proposal, in bounded memory.
    perms = np.array(list(permutations(range(c.shape[-1]))))
    abs_c = np.abs(c)
    mcc, leak = [], []
    for block in np.array_split(abs_c, max(1, (len(c) + 255) // 256)):
        k = block.shape[-1]
        axis = np.arange(k)
        vals = block[:, axis[:, None], perms.T].mean(axis=1)
        cols = perms[np.argmax(vals, axis=1)]
        off = block.copy()
        off[np.arange(len(block))[:, None], axis, cols] = 0
        mcc.extend(block[np.arange(len(block))[:, None], axis, cols].mean(axis=1))
        leak.extend(off.max(axis=(1, 2)))
    return np.asarray(mcc), np.asarray(leak)


def optimize(moment, r0, target, leakage):
    k = len(r0)
    tri = np.triu_indices(k)
    v, w = np.where(~np.eye(k, dtype=bool))
    row_jacobian = np.eye(k)[w]
    diag = np.arange(k)
    start = aligned(moment, r0)
    m0, l0, _ = readout(moment.correlation(start))

    def eq(x):
        q = x[:-1].reshape(k, k)
        return (q @ q.T - np.eye(k))[tri]

    def eq_jac(x):
        q = x[:-1].reshape(k, k)
        i, j = tri
        gradient = np.eye(k)[i, :, None] * q[j, None, :] + np.eye(k)[j, :, None] * q[i, None, :]
        return np.column_stack((gradient.reshape(len(i), -1), np.zeros(len(i))))

    def ineq(x):
        q, margin = x[:-1].reshape(k, k), x[-1]
        c = moment.correlation(q)
        off = c[v, w]
        return np.r_[np.trace(c) / k - target - margin, leakage - off - margin, leakage + off - margin]

    def ineq_jac(x):
        q = x[:-1].reshape(k, k)
        _, dc = moment.derivative(q)
        grad = (row_jacobian[:, :, None] * dc[v, w][:, None, :]).reshape(len(v), -1)
        return np.column_stack((np.vstack((dc[diag, diag].ravel() / k, -grad, grad)),
                                -np.ones(1 + 2 * len(v))))

    loss_jac = np.r_[np.zeros(k * k), -1.]
    result = minimize(lambda x: -x[-1], np.r_[start.ravel(), min(m0 - target, leakage - l0)],
                      jac=lambda x: loss_jac, method="SLSQP",
                      constraints=({"type": "eq", "fun": eq, "jac": eq_jac},
                                   {"type": "ineq", "fun": ineq, "jac": ineq_jac}),
                      options={"maxiter": 180, "ftol": 1e-11})
    return polar(result.x[:-1].reshape(k, k)), int(result.status)


def witness(moment, star, target, limit, seed=31):
    k = len(star)
    cov_axes = np.linalg.eigh(moment.cov)[1].T
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(4096, k, k)))
    q *= np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    library = np.concatenate(([star, np.eye(k), cov_axes], q))
    if k == 2:
        th = np.linspace(0, np.pi / 2, 8192, endpoint=False)
        c, s = np.cos(th), np.sin(th)
        library = np.concatenate((library, np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)))
    score, leak = batch_readout(moment.correlation(library))
    margin = np.minimum(score - target, limit - leak)
    chosen = list(dict.fromkeys([0, 1, 2, *np.argsort(-margin, kind="stable")[:7]]))
    store = [library[np.argmax(margin)]]
    exits = []
    for j in chosen:
        q, status = optimize(moment, library[j], target, limit)
        store.append(q)
        exits.append(status)
    store = np.stack(store)
    mccs, leaks = batch_readout(moment.correlation(store))
    rule = (mccs >= target) & (leaks < limit)
    order = np.lexsort((-np.minimum(mccs - target, limit - leaks), ~rule))
    q = store[order[0]]
    return q, dict(starts=len(chosen), library_size=len(library), exits=exits,
                   rotations=store, library_mcc=score, library_leak=leak)


def row_bound(projected, leakage):
    """Return valid rowwise dual upper bounds even if the auxiliary optimizer stalls."""
    k = len(projected)
    bounds, cert = [], []
    for i, b in enumerate(projected):
        a = np.delete(projected, i, axis=0)
        def dual(x):
            mu = x[:k-1] - x[k-1:]
            residual = b - a.T @ mu
            n = np.linalg.norm(residual)
            grad = a @ residual / max(n, 1e-16)
            return n + leakage * x.sum(), np.r_[leakage - grad, leakage + grad]
        sol = minimize(dual, np.zeros(2 * (k - 1)), jac=True, method="L-BFGS-B",
                       bounds=[(0, None)] * (2 * (k - 1)),
                       options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 300})
        mu = sol.x[:k-1] - sol.x[k-1:]
        val = np.linalg.norm(b - a.T @ mu) + leakage * np.abs(mu).sum()
        bounds.append(float(min(val, np.linalg.norm(b)) + PAD))
        cert.append(mu)
    return float(np.mean(bounds)), np.stack(cert), bounds


def circle_bound(moment, limit, n=65536):
    """Cover unoriented rotation rows modulo sign and enforce fixed diagonal assignment."""
    th = (np.arange(n) + .5) * np.pi / n
    c, s = np.cos(th), np.sin(th)
    r = np.stack((c, -s, s, c), axis=-1).reshape(-1, 2, 2)
    abs_c = np.abs(moment.correlation(r))
    m = np.diagonal(abs_c, axis1=-2, axis2=-1).mean(axis=1)
    l = abs_c[:, [0, 1], [1, 0]].max(axis=1)
    eps = moment.condition * np.pi / (2 * n) + PAD
    keep = (l - eps) < limit
    return float(min(1., np.max(m[keep]) + eps)) if keep.any() else float(-1.), float(eps), int(keep.sum())
