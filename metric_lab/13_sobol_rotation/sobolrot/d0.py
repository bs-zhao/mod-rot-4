"""E05/D0 route (README 4/E05): the decoder corrected by the OBSERVED TRAIN data.  Blind: reads Z, X, Y, splits and the frozen decoder only.
eta(z,x) = d(z,x) + sum_ab theta_ab phi_a(z) psi_b(x);  phi = orthonormal polynomials (total degree Dz) of the standardised latent,
psi = whitened polynomials (degree Dx) of the standardised stimulus.  Class B: Bernoulli likelihood, class C: least squares.
Ridge strength is chosen on VALIDATION subjects; lambda = inf (the decoder itself) is a candidate.  The penalty is isotropic within each z-degree
for Hermite tensors, so the family does not prefer any latent axis.  This estimates logit E[Y|Z,X], NOT an unbiased f(T,x)."""
import numpy as np
from sobolrot.pce import multi_indices, design

LAMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


class Basis:
    def __init__(self, Ztr, Xs, Dz, Dx):
        self.c = Ztr.mean(0); self.s = float(np.sqrt(Ztr.var(0).mean())); self.Az = multi_indices(Ztr.shape[1], Dz); self.Ax = multi_indices(Xs.shape[1], Dx)
        G = design(Xs, self.Ax, "hermite"); ev, U = np.linalg.eigh(G.T @ G / len(G)); ok = ev > 1e-6 * ev.max(); self.W = U[:, ok] / np.sqrt(ev[ok])
    def z(self, Z): return design((Z - self.c) / self.s, self.Az, "hermite")
    def x(self, X): return design(X, self.Ax, "hermite") @ self.W


def offsets(pl, Xs, ids):
    """decoder eta at every trial of the listed subjects, list of arrays"""
    import torch
    from wave4_2.surfaces import DecoderSurface
    s = DecoderSurface(pl); dev = "cuda" if torch.cuda.is_available() else "cpu"; net = s.net.to(dev); row = np.concatenate([np.arange(pl.starts[i], pl.starts[i] + pl.counts[i]) for i in ids])
    sub = np.repeat(ids, pl.counts[ids]); out = []
    with torch.no_grad():
        for q in range(0, len(row), 400000):
            r = row[q:q + 400000]; o = net(torch.as_tensor(np.column_stack([Xs[r], pl.z[sub[q:q + 400000]]]), dtype=torch.float64, device=dev))
            out.append((o[:, 0] * s.ys + s.ym if s.continuous else o[:, 1] - o[:, 0]).cpu().numpy())
    return row, np.repeat(np.arange(len(ids)), pl.counts[ids]), np.concatenate(out), s.continuous


def nll(eta, y, cont): return float(np.mean((y - eta) ** 2)) if cont else float(np.mean(np.logaddexp(0, eta) - y * eta))


def fit(pl, Dz=3, Dx=2, y=None, lams=LAMS, ids=None):
    """y: optional replacement target per trial (eval-only ceilings pass the noise-free expectation)."""
    y = np.asarray(pl.y if y is None else y, float).ravel(); Xs = (pl.x - pl.x_mean) / pl.x_std; tr = np.asarray(pl.splits["train"], int) if ids is None else ids; va = np.asarray(pl.splits["validation"], int)
    rng = np.random.default_rng(13); B = Basis(pl.z[np.asarray(pl.splits["train"], int)], Xs[rng.choice(len(Xs), 100000)], Dz, Dx)
    rt, st, dt, cont = offsets(pl, Xs, tr); rv, sv, dv, _ = offsets(pl, Xs, va)
    Ft, Fv = B.z(pl.z[tr]), B.z(pl.z[va]); Pt, Pv = B.x(Xs[rt]), B.x(Xs[rv]); yt, yv = y[rt], y[rv]; q, b = Ft.shape[1], Pt.shape[1]; cut = np.r_[0, np.cumsum(pl.counts[tr])]
    pred = lambda F, P, s, th: np.einsum("nb,nb->n", (F @ th)[s], P)
    FF = np.einsum("na,nb->nab", Ft, Ft).reshape(len(Ft), -1)
    def normal(th):
        e = dt + pred(Ft, Pt, st, th); r, w = (yt - e, np.ones_like(e)) if cont else (lambda p: (yt - p, np.maximum(p * (1 - p), 1e-9)))(1 / (1 + np.exp(-e)))
        g = Ft.T @ np.add.reduceat(Pt * r[:, None], cut[:-1], 0)                         # q x b
        S = np.stack([(Pt[i:j] * w[i:j, None]).T @ Pt[i:j] for i, j in zip(cut[:-1], cut[1:])]).reshape(len(Ft), -1)
        H = (FF.T @ S).reshape(q, q, b, b).transpose(0, 2, 1, 3).reshape(q * b, q * b); return g.ravel() / len(yt), H / len(yt)
    res = [dict(lam=np.inf, val=nll(dv, yv, cont))]; best = np.zeros((q, b)); bv = res[0]["val"]; th = np.zeros((q, b)); H0 = None
    for lam in sorted(lams, reverse=True):
        for it in range(1 if cont else 4):
            if cont and H0 is not None: g, H = g0, H0; th = np.zeros((q, b))
            else: g, H = normal(th); g0, H0 = g, H
            mu = lam * np.trace(H) / len(H); d = np.linalg.solve(H + mu * np.eye(len(H)), g - mu * th.ravel()).reshape(q, b); th = th + d
            if np.abs(d).max() < 1e-7: break
        v = nll(dv + pred(Fv, Pv, sv, th), yv, cont); res.append(dict(lam=lam, val=v))
        if v < bv: bv, best = v, th.copy()
    return dict(basis=B, theta=best, path=res, cont=cont)


def corrected(evalf, rowsX, c0, s0, fitted):
    """wrap a contrast-engine evalf(W, j) (frame coordinates W, stepped-row set j) with the fitted correction"""
    B, th = fitted["basis"], fitted["theta"]; PX = [B.x(r) @ th.T for r in rowsX]
    return lambda W, j: evalf(W, j) + B.z(c0 + s0 * W) @ PX[j].T
