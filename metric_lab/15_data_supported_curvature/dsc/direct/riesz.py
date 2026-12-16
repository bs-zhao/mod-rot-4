"""Moment balancing for E_q[phi(V,X) D_v g], without response fitting."""
import numpy as np

from .basis import monomials, outer, weights


def fit(v, stimulus_gram, ridge=1e-4, degree=3):
    p, g, h = monomials(v, degree)
    phi = weights(v)[0]
    n, xdim, _ = stimulus_gram.shape
    pm = p.shape[1]
    joint = np.einsum("nxy,nij->xiyj", stimulus_gram, outer(p, p), optimize=True).reshape(xdim * pm, -1) / n
    rhs_h = np.einsum("nxy,nv,niab->xiyvab", stimulus_gram, phi, h, optimize=True)
    rhs_g = np.einsum("nxy,nv,nia->xiyva", stimulus_gram, phi, g, optimize=True)
    rhs_h = rhs_h.reshape(xdim * pm, -1) / n
    rhs_g = rhs_g.reshape(xdim * pm, -1) / n
    # Equilibration prevents high-degree terms setting the ridge for all coordinates.
    norm = np.sqrt(np.maximum(np.diag(joint), 1e-12))
    gram = joint / outer(norm, norm)
    eig, axes = np.linalg.eigh((gram + gram.T) * .5)
    mask = eig > 1e-8 * eig[-1]
    rhs = np.column_stack((rhs_h, rhs_g))
    coeff = axes[:, mask] @ ((axes[:, mask].T @ (rhs / norm[:, None])) / (eig[mask, None] + ridge))
    coeff /= norm[:, None]
    error = float(np.linalg.norm(joint @ coeff - rhs) / np.linalg.norm(rhs))
    return coeff, dict(rank=int(mask.sum()), condition=float(eig[-1] / eig[mask][0]), balance_residual=error)
