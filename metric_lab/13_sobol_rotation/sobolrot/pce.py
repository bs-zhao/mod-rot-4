"""Orthonormal polynomial chaos (E02 Hermite / E03 Legendre) with exact rotation.

Conventions (README 1.2): column vectors, U = R V.  A base-frame polynomial
f(w) (w = (V - c) / s, s a scalar) is represented by coefficients C (P x G) on a
fixed product basis; G columns are (anchor, X row) pairs.  The rotated function
f_R(u) = f(R^T u); with row-vector points u this is f(u @ R).  f_R is again a
polynomial of the same total degree <= D, so its coefficients on the *target*
orthonormal product basis are obtained exactly by least squares on a fixed,
well-conditioned point set (no refitting, no decoder call):

    C_R = pinv(Phi_t(Q)) @ Phi_b(Q @ R / rho) @ C

Hermite (M01-G): target basis orthonormal under N(0, I); rotation is closed
within each total degree, so the per-degree energy is invariant (tested).
Legendre (M02-LU): target basis orthonormal under Uniform([-1, 1]^k) in the
ROTATED coordinates (the box turns with R).  The base polynomial was fitted on
the circumscribed ball of radius sqrt(k) and is stored on Legendre(w / sqrt(k)),
rho = sqrt(k).  Product Legendre is NOT closed under rotation within a degree;
cross-degree terms appear and the total variance changes with R (recorded).
"""
import itertools
import numpy as np


def multi_indices(k, D):
    """All alpha in N^k with |alpha| <= D, sorted by total degree then reversed lex."""
    A = [a for a in itertools.product(range(D + 1), repeat=k) if sum(a) <= D]
    A.sort(key=lambda a: (sum(a), tuple(-x for x in a)))
    return np.array(A, dtype=int).reshape(-1, k)


def basis1d(x, D, kind):
    """Orthonormal 1-D polynomials, shape x.shape + (D+1,)."""
    x = np.asarray(x, float)
    out = np.empty(x.shape + (D + 1,))
    out[..., 0] = 1.0
    if D == 0:
        return out
    if kind == "hermite":                      # probabilists' He_n / sqrt(n!)
        out[..., 1] = x
        for n in range(1, D):
            out[..., n + 1] = (x * out[..., n] - np.sqrt(n) * out[..., n - 1]) / np.sqrt(n + 1)
    elif kind == "legendre":                   # sqrt(2n+1) P_n, orthonormal for Uniform(-1,1)
        P = np.empty_like(out); P[..., 0] = 1.0; P[..., 1] = x
        for n in range(1, D):
            P[..., n + 1] = ((2 * n + 1) * x * P[..., n] - n * P[..., n - 1]) / (n + 1)
        out = P * np.sqrt(2 * np.arange(D + 1) + 1)
    else:
        raise ValueError(kind)
    return out


def design(W, A, kind):
    """Phi[n, a] = prod_i b_{A[a,i]}(W[n,i])."""
    W = np.atleast_2d(W); k = W.shape[1]; D = int(A.max()) if A.size else 0
    B = basis1d(W, D, kind).reshape(len(W), -1)     # N x k(D+1)
    idx = A + (D + 1) * np.arange(k)[None, :]
    Phi = np.take(B, idx[:, 0], axis=1)
    for i in range(1, k):
        Phi *= np.take(B, idx[:, i], axis=1)
    return Phi


class Rotator:
    """Exact coefficient map R -> C_R for one measure kind and (k, D)."""

    def __init__(self, k, D, kind, seed=0):
        self.k, self.D, self.kind = k, D, kind
        self.A = multi_indices(k, D); P = len(self.A)
        rng = np.random.default_rng([seed, 13, 501, k, D])
        n = int(1.5 * P) + 16
        if kind == "hermite":
            Q = rng.standard_normal((n, k)); self.rho = 1.0
        else:
            Q = rng.uniform(-1, 1, (n, k)); self.rho = np.sqrt(k)
        self.Q = Q
        Phi = design(Q, self.A, kind)
        self.pinv = np.linalg.pinv(Phi)
        self.cond = float(np.linalg.cond(Phi))

    def base_design(self, W):
        """Design matrix of the base-frame representation at base points W."""
        return design(W / self.rho, self.A, self.kind)

    def operator(self, R):
        return self.pinv @ self.base_design(self.Q @ R)

    def rotate(self, C, R):
        P, G = C.shape
        Phi = self.base_design(self.Q @ R)
        if G < P:
            return self.pinv @ (Phi @ C)
        return (self.pinv @ Phi) @ C


def fit_coefficients(W, Y, A, kind, rho=1.0, lam=1e-8):
    """Ridge least squares of Y (N x G) on the base design at W/rho; intercept unpenalised.
    lam is relative to the mean diagonal of Phi^T Phi; returns C (P x G), condition number."""
    Phi = design(W / rho, A, kind)
    G = Phi.T @ Phi
    pen = lam * np.trace(G) / len(G) * np.ones(len(G)); pen[0] = 0.0
    C = np.linalg.solve(G + np.diag(pen), Phi.T @ Y)
    return C, float(np.linalg.cond(Phi))


def predict(C, W, A, kind, rho=1.0):
    return design(W / rho, A, kind) @ C
