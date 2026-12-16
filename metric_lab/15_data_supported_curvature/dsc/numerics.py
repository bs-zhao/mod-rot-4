"""Pure numerical controls for supported derivative and geometry estimates."""
import numpy as np

from .direct.basis import monomials


def stencil(delta, weights, degree=2, max_condition=1e6):
    """Minimum weighted-norm polynomial-exact gradient/Hessian stencil."""
    dim = delta.shape[1]
    p, _, _ = monomials(delta, degree)
    _, targets_g, targets_h = monomials(np.zeros((1, dim)), degree)
    rhs = np.column_stack((targets_g[0], targets_h[0].reshape(len(targets_h[0]), -1)))
    root = np.sqrt(weights)
    basis = p * root[:, None]
    u, s, vt = np.linalg.svd(basis, full_matrices=False)
    valid = len(s) == p.shape[1] and s[-1] > 0 and s[0] / s[-1] < max_condition
    rank = int((s > s[0] / max_condition).sum())
    if not valid:
        return None, dict(rank=rank, dimension=p.shape[1], condition=None)
    result = (u @ ((vt @ rhs) / s[:, None])) * root[:, None]
    return result, dict(rank=rank, dimension=p.shape[1], condition=float(s[0] / s[-1]),
                        l1=float(np.abs(result).sum(axis=0).max()), l2=float(np.linalg.norm(result, axis=0).max()),
                        residual=float(np.max(np.abs(p.T @ result - rhs))))


def normal_projection(grad, hess, response_mass, threshold=1e-4):
    root = np.sqrt(response_mass)
    jw = grad * root[:, None]
    hw = hess * root[:, None, None]
    u, s, vt = np.linalg.svd(jw, full_matrices=False)
    keep = s > s[0] * threshold
    axes = u[:, keep]
    b = hw.reshape(len(hw), -1)
    tangent = axes @ (axes.T @ b)
    normal = b - tangent
    if keep.sum() < grad.shape[1] or grad.shape[0] <= grad.shape[1]:
        return None, tangent.reshape(hw.shape), dict(rank=int(keep.sum()), status="rank_or_response_deficiency")
    return normal.reshape(hw.shape), tangent.reshape(hw.shape), dict(
        rank=int(keep.sum()), status="ok", normal_fraction=float(np.linalg.norm(normal)**2 / max(np.linalg.norm(b)**2, 1e-30)),
        residual=float(np.linalg.norm(axes.T @ normal)))


def smooth_hessian(grad, displacement, covariance):
    score = np.linalg.solve(covariance, displacement.T).T
    h = grad.T @ score / len(score)
    return (h + h.T) / 2
