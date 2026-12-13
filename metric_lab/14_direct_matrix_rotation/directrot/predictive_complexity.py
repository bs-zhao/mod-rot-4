"""DM-E: penalised prediction as the rotation objective.
    L(R) = min_C  1/2 E || F - psi(U) C M ||^2 + lambda * penalty(C),        U = R V
psi : normalised Hermite polynomials of complete total degree <= D.  Degree blocks transform orthogonally under rotation, so an l2 penalty (and the
      unpenalised fit) is blind to R, while an l1 / group penalty is not: it is smallest where few coordinate-specific terms carry the prediction.
M   : stimulus monomials scaled to unit sd, so a non-zero of C is one 'latent term x stimulus term'.
el  : element-wise l1 (latent term x stimulus term);   gr : group lasso over stimulus terms (one group per latent term)
lambda = fixed fraction of the rotation-invariant scale  s = sqrt(E||F_centred||^2 / number of stimulus terms)."""
import itertools
import numpy as np
from math import factorial
LAM = (.1, .03, .01, .003)


def terms(k): D = 3 if k <= 4 else 2; return np.array(sorted([a for a in itertools.product(range(D + 1), repeat=k) if 0 < sum(a) <= D], key=lambda a: (sum(a), tuple(-x for x in a))))
def hermite(U, A):
    """U (..., k) -> (..., P) normalised probabilists' Hermite products"""
    h = [np.ones_like(U), U]; [h.append(U * h[-1] - (d - 1) * h[-2]) for d in range(2, A.max() + 1)]; h = [q / np.sqrt(factorial(d)) for d, q in enumerate(h)]; out = 1.
    for j in range(A.shape[1]): out = out * np.stack([q[..., j] for q in h], -1)[..., A[:, j]]
    return out


def state(V, F, xb, seed):
    k = V.shape[1]; W = (V - V.mean(0)) / np.sqrt(V.var(0).mean()); A = terms(k); P = hermite(W, A); pm = P.mean(0); P = P - pm; f = F - F.mean(0)
    X = xb.W.copy(); Gx0 = np.linalg.pinv(X.T @ X); M = (Gx0 @ X.T).T                                          # phi = mono @ W  ->  coefficient c_phi = W^+ c_mono;  M: (mono, phi)
    X = np.linalg.pinv(X.T); keep = xb.A.sum(1) >= 0; sd = np.sqrt(np.maximum((X ** 2).sum(1), 1e-12)); M = X / sd[:, None]                                  # mono = X phi (phi orthonormal): unit second moment
    g = np.random.default_rng([seed, 81]); pts = g.standard_normal((4 * len(A) + 8, k)); Hp = hermite(pts, A); H1 = np.c_[np.ones(len(pts)), Hp]
    return dict(EA=A, EG=P.T @ P / len(P), EB=P.T @ f @ M.T / len(P), EX=M @ M.T, EP=pts, EI=np.linalg.pinv(H1)[1:], Es=np.array(np.sqrt((f ** 2).sum(1).mean() / len(M))), Ev=np.array((f ** 2).sum(1).mean()))


def features(S, R, want, iters=60):
    names = [f"E{t}{l:g}" for t in ("el", "gr") for l in LAM]; need = [n for n in names if want(n)]; F = {}
    if not need: return F
    T = np.matmul(S["EI"], hermite(np.matmul(S["EP"], np.swapaxes(R, 1, 2)), S["EA"])); G = np.matmul(np.swapaxes(T, 1, 2), np.matmul(S["EG"], T)); B = np.matmul(np.swapaxes(T, 1, 2), S["EB"]); X = S["EX"]; step = 1 / (np.linalg.eigvalsh(S["EG"])[-1] * np.linalg.eigvalsh(X)[-1] * 1.02)
    for n in need:
        lam = float(n[3:]) * float(S["Es"]); t = lam * step; C = np.zeros_like(B); Y = C; a = 1.
        for _ in range(iters):
            N = Y - step * (np.matmul(G, Y) @ X - B)
            if n[1:3] == "el": N = np.sign(N) * np.maximum(np.abs(N) - t, 0)
            else: q = np.sqrt((N ** 2).sum(-1, keepdims=True)); N = N * np.maximum(1 - t * np.sqrt(N.shape[-1]) / np.maximum(q, 1e-300), 0)
            b = (1 + np.sqrt(1 + 4 * a * a)) / 2; Y = N + (a - 1) / b * (N - C); C, a = N, b
        fit = .5 * ((np.matmul(G, C) @ X) * C).sum((1, 2)) - (B * C).sum((1, 2)); pen = np.abs(C).sum((1, 2)) if n[1:3] == "el" else np.sqrt((C ** 2).sum(-1)).sum(1) * np.sqrt(C.shape[-1]); F[n] = (fit + lam * pen) / float(S["Ev"])
    return F
