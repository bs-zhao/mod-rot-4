"""E01: direct pick-freeze Sobol reference (no polynomial model, no derivatives).

Independent scrambled-Sobol A and B matrices are generated from ONE joint
2k-dimensional low-discrepancy sequence (columns 0..k-1 -> A, k..2k-1 -> B),
never from two halves of one k-dimensional sequence.  For a latent subset S,
AB_S takes A on S and B elsewhere.

    closed C(S) = mean(f(A) * f(AB_S)) - mean(f(A)) * mean(f(B))     (Saltelli-type, cross-mean)
    total  T(S) = mean((f(A) - f(BA_S))^2) / 2,  BA_S = B on S, A elsewhere  (Jansen)

Pure ANOVA energies follow by Mobius inversion over subsets.  f maps an
(N x k) array of reference-measure points to (N x m) outputs (one column per
complete X row); variances are averaged over X rows (conditional ANOVA).
Raw values are returned; negative mass is reported, never silently clipped.
"""
import itertools
import numpy as np
from scipy.stats import qmc, norm


def ab_matrices(k, n_log2, seed, kind):
    s = qmc.Sobol(2 * k, scramble=True, seed=np.random.default_rng([seed, 13, 901, k]))
    Z = s.random_base2(n_log2)
    Z = np.clip(Z, 1e-12, 1 - 1e-12)
    W = norm.ppf(Z) if kind == "gaussian" else 2 * Z - 1
    return W[:, :k], W[:, k:]


def subsets(k, max_order=None):
    mo = k if max_order is None else max_order
    return [S for r in range(1, mo + 1) for S in itertools.combinations(range(k), r)]


def sobol_direct(f, k, n_log2=12, seed=0, kind="gaussian", max_order=None):
    A, B = ab_matrices(k, n_log2, seed, kind)
    fA, fB = f(A), f(B)
    mu2 = fA.mean(0) * fB.mean(0)
    var = 0.5 * (fA.var(0) + fB.var(0))
    closed, total = {}, {}
    for S in subsets(k, max_order):
        m = np.zeros(k, bool); m[list(S)] = True
        AB = np.where(m, A, B); BA = np.where(m, B, A)
        fAB = f(AB); fBA = f(BA)
        closed[S] = (fA * fAB).mean(0) - mu2
        total[S] = 0.5 * ((fA - fBA) ** 2).mean(0)
    pure = {}
    for S in closed:
        pure[S] = sum((-1) ** (len(S) - len(T)) * closed[T] for r in range(1, len(S) + 1)
                      for T in itertools.combinations(S, r))
    out = dict(var=var.mean(), closed={S: float(v.mean()) for S, v in closed.items()},
               total={S: float(v.mean()) for S, v in total.items()},
               pure={S: float(v.mean()) for S, v in pure.items()})
    if max_order is None or max_order >= k:
        tot_pure = sum(out["pure"].values())
        neg = sum(-v for v in out["pure"].values() if v < 0)
        out["closure_rel"] = float(abs(tot_pure - out["var"]) / max(out["var"], 1e-300))
        out["neg_mass_rel"] = float(neg / max(out["var"], 1e-300))
    return out


def pce_sobol(C, A):
    """Pure / total energies from orthonormal coefficients C (P x m), A (P x k), constant first."""
    k = A.shape[1]; e = (C[1:] ** 2).mean(1); a = A[1:] > 0
    pure, total = {}, {}
    for S in subsets(k):
        m = np.zeros(k, bool); m[list(S)] = True
        pure[S] = float(e[(a == m).all(1)].sum())
        total[S] = float(e[a[:, m].any(1)].sum())
    return dict(var=float(e.sum()), pure=pure, total=total)
