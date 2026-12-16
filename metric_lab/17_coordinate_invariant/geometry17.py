"""Pullbacks expressed in the common frame anchored by the polar factor."""
import numpy as np


def powers(a, exponent):
    values, axes = np.linalg.eigh((a + a.T) / 2.)
    if values[0] <= 0.:
        raise ValueError("Expected a positive definite metric")
    return (axes * values**exponent) @ axes.T


def polar(a):
    u, s, vh = np.linalg.svd(a)
    if s[-1] <= s[0] * 1e-10:
        raise ValueError("Ill-conditioned affine map")
    return u @ vh, (vh.T * s) @ vh


def decoder_chain(fields, q, v_scale):
    """Original-to-s9 scale then s9 coordinate to the orthogonally aligned frame."""
    return pull(fields, np.diag(v_scale) @ q.T)


def pull(fields, j, hj=None):
    g, h, x = fields
    if j.ndim == 2:
        j = np.broadcast_to(j, (len(g), *j.shape))
    grad = np.einsum("nxi,nia->nxa", g, j)
    hess = np.einsum("nia,nxij,njb->nxab", j, h, j, optimize=True)
    if hj is not None:
        hess += np.einsum("nxi,niab->nxab", g, hj)
    mixed = np.einsum("nxip,nia->nxap", x, j)
    return grad, hess, mixed


def affine_conditions(a, factors):
    q, s = polar(a)
    b = q @ s @ q.T
    unit = np.exp(np.linalg.slogdet(b)[1] / len(b))
    diag_scale = np.diag(np.diag(b))
    normalized = powers(diag_scale, -.5) @ b @ powers(diag_scale, -.5)
    normalized /= np.exp(np.linalg.slogdet(normalized)[1] / len(b))
    matrices = dict(identity=np.eye(len(q)), orthogonal=np.eye(len(q)),
                    uniform=unit * np.eye(len(q)), axial_scale=diag_scale,
                    determinant_one_mixing=normalized, affine=b)
    matrices.update({f"path_{t:.2f}": (np.eye(len(q)) if t == 0 else q @ powers(s, t) @ q.T) for t in factors})
    return q, b, matrices


def jets(q, b, cubic_j, cubic_h):
    k = len(q)
    j = cubic_j @ q.T
    h = np.einsum("nidc,ad,bc->niab", cubic_h, q, q, optimize=True)
    idx = np.arange(k)
    jaxial = np.zeros_like(j)
    jaxial[:, idx, idx] = (j - b)[:, idx, idx]
    haxial = np.zeros_like(h)
    haxial[:, idx, idx, idx] = h[:, idx, idx, idx]
    return dict(axial_nonlinear=(b + jaxial, haxial),
                cross_nonlinear=(j - jaxial, h - haxial),
                cubic_jacobian=(j, None), cubic_full=(j, h))
