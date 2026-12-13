"""F4 / G: blind information in the distribution of Z alone (optional component, always reported as its own lane).
Hypothesis: the generative parameters are independent across subjects, so the true axes minimise the mutual information of U = R V.
Because rotations preserve joint entropy,  MI(R) = sum_i H(U_i) - const  with H(U_i) = h(r_i) + log sd(r_i),  a sum over the rows r_i of R.
h (standardised marginal entropy minus the Gaussian value, in nats, <= 0) is an even function on the sphere; it is estimated by m-spacings on
many directions and stored as an even homogeneous polynomial, which makes every later evaluation exact algebra with no pass over subjects.
For Gaussian Z h is ~0 in every direction: the component then carries no weight by itself, without any model-specific switch."""
import itertools
import numpy as np


def spacing_entropy(U):
    n = len(U); m = int(np.sqrt(n)); s = np.sort(U, 0); return np.log(np.maximum(s[m:] - s[:-m], 1e-12) * (n + 1) / m).mean(0) - np.log(U.std(0)) - .5 * np.log(2 * np.pi * np.e)
def exponents(k, cap=500, dmax=8):
    for d in range(dmax, 1, -2):
        A = np.array([a for a in itertools.product(range(d + 1), repeat=k) if sum(a) == d])
        if len(A) <= cap: return A
def monomials(r, A):
    """r: (n,k)"""
    pw = np.stack([r ** d for d in range(A.max() + 1)], 0); out = np.ones((len(r), len(A)))
    for j in range(r.shape[1]): out *= pw[A[:, j], :, j].T
    return out


def quadratic_form(A, c):
    """even homogeneous polynomial sum_a c_a r^a as m(r)^T M m(r) with m = monomials of half the degree (much cheaper for k = 6)"""
    k, q = A.shape[1], int(A[0].sum()) // 2; B = np.array([a for a in itertools.product(range(q + 1), repeat=k) if sum(a) == q]); at = {tuple(a): i for i, a in enumerate(A)}; I = np.array([[at[tuple(x + y)] for y in B] for x in B]); return B, (c / np.bincount(I.ravel(), minlength=len(A)))[I]


def state(V, seed):
    V = V - V.mean(0); k = V.shape[1]; n = len(V); A = exponents(k); g = np.random.default_rng([seed, 61]); r = g.standard_normal((max(3000, 8 * len(A)), k)); r /= np.linalg.norm(r, axis=1, keepdims=True)
    h = np.concatenate([spacing_entropy(V @ q.T) for q in np.array_split(r, max(1, len(r) // 100))]); m = len(r) * 4 // 5; P = monomials(r, A); ridge = 1e-8 * np.eye(len(A)) * (P ** 2).sum(0).mean(); c = np.linalg.solve(P[:m].T @ P[:m] + ridge, P[:m].T @ h[:m]); e = P[m:] @ c - h[m:]
    c = np.linalg.solve(P.T @ P + ridge, P.T @ h); info = dict(h_min=float(h.min()), h_max=float(h.max()), h_fit_rmse=float(np.sqrt((e ** 2).mean())), h_fit_r2=float(1 - (e ** 2).mean() / h[m:].var()))
    B, M = quadratic_form(A, c); return dict(rz=np.array(min((h.max() - h.min()) / .05, 1.)), hA=B, hc=M, ZC=V.T @ V / n, Z3=np.einsum("ni,nj,nl->ijl", V, V, V, optimize=True) / n, Z4=np.einsum("ni,nj,nl,nm->ijlm", V, V, V, V, optimize=True) / n), info


def features(S, R, want):
    n, k0, k = R.shape; F = {}; r = R.reshape(-1, k); var = np.einsum("ni,ij,nj->n", r, S["ZC"], r).reshape(n, k0)
    if want("ZH"): m = monomials(r, S["hA"]); F["ZH"] = ((m @ S["hc"]) * m).sum(1).reshape(n, k0)
    if want("ZS"): F["ZS"] = .5 * np.log(var)
    if want("ZK"): rr = np.einsum("ni,nj->nij", r, r).reshape(len(r), -1); F["ZK"] = ((rr @ S["Z4"].reshape(k * k, -1)) * rr).sum(1).reshape(n, k0) / var ** 2 - 3
    if want("ZT"): P = np.einsum("nia,nib->niab", R, R).reshape(n, k0, k * k); F["ZT"] = np.matmul(P @ S["Z3"].reshape(k * k, k), np.swapaxes(R, 1, 2)) / (var[:, :, None] * np.sqrt(var[:, None]))   # E[u_i^2 u_j]
    return F
