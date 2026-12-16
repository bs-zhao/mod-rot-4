"""Panel energies evaluated by the unchanged eight historical metric functions."""
import numpy as np

import common17
from registry import Features, REG, legacy
L03 = legacy.L03


EXTRA = ("UX.col.a0.soft.0.03", "UX.global.soft.0.03", "UU.self.soft.0.01")


def moment(fields):
    g, h, ux = fields
    k, p = ux.shape[-2:]
    mg = g.reshape(-1, k)
    mh = h.reshape(-1, k*k)
    mu = ux.reshape(-1, k, p)
    return (mg.T @ mg / len(mg), mh.T @ mh / len(mh),
            np.einsum("nip,njp->pij", mu, mu, optimize=True) / len(mu))


def dual_rotation(q):
    k = q.shape[-1]
    return np.einsum("...ia,...jb->...ijab", q, q).reshape(*q.shape[:-2], k*k, k*k)


def energies(mat, q, rq=None):
    g, h, ux = mat
    k = q.shape[-1]
    if rq is None:
        rq = dual_rotation(q)
    ge = np.sum((q @ g) * q, axis=-1)
    he = np.sum((rq @ h) * rq, axis=-1).reshape(len(q), k, k)
    xe = np.einsum("qia,pab,qib->qip", q, ux, q, optimize=True)
    return [np.maximum(a, 0.) for a in (ge, he, xe)]


def historical(mat, q, ids, rq=None, *, zero_roundoff=False):
    ge, he, xe = energies(mat, q, rq)
    if zero_roundoff:
        tol = 64 * np.finfo(float).eps
        for a in (ge, he, xe):
            axes = tuple(range(1, a.ndim))
            a[a <= tol * a.sum(axis=axes, keepdims=True)] = 0.
    val = np.empty((len(q), len(ids)))
    for i, (g, h, ux) in enumerate(zip(ge, he, xe)):
        f = Features({}, q[i])
        f.memo.update(G=g, UU=h, UU_IN=h, UX=ux)
        for j, name in enumerate(ids):
            val[i, j] = f.score(name) if name in REG else L03[name.split("|", 1)[1]](ux, h, {})
    return val


def corrected(mat, metric):
    from geometry17 import powers
    u = powers(metric, -.5)
    k = len(u)
    kron = np.kron(u, u)
    g, h, x = mat
    return u @ g @ u, kron @ h @ kron, u @ x @ u


def standardized_shapes(mat, rotations):
    """Scale homogeneous UX and quotient-based coupling of normalized Hessian energy."""
    _, h, x = energies(mat, rotations)
    t = np.maximum(x.sum(axis=(1, 2)), 1e-30)
    col = x.sum(axis=-2, keepdims=True)
    nx = np.divide(x, col, out=np.zeros_like(x), where=col > 1e-20 * t[:, None, None])
    ux = -np.expm1(-nx / .03).mean(axis=(1, 2))
    norm = np.sqrt(np.maximum(h.sum(axis=-1), 0.))
    denom = norm[:, :, None] * norm[:, None, :]
    q = np.divide(h, denom, out=np.zeros_like(h), where=denom > 1e-18)
    mask = ~np.eye(h.shape[-1], dtype=bool)
    hcross = q[:, mask].mean(axis=-1)
    return np.column_stack((ux, hcross, .5 * (ux + hcross)))
