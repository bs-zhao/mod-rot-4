"""DM-C / DM-D: response surfaces fitted directly to observed trials (no decoder, no per-subject coefficients).
    g(E[Y | v, x]) = sum_{a,b} C_ab  v^a  phi_b(x),      g = logit (binary) or identity (continuous)
v is constant within a subject, so the normal equations are sums of Kronecker products  p_s p_s^T (x) Phi_s^T W_s Phi_s.
The penalty is the Frobenius norm of the symmetric coefficient tensor of every latent degree >= 1 (stimulus-only terms are free up to a
negligible ridge), which makes 'rotate the fit' and 'rotate then refit' identical.  lambda is chosen by the NLL / MSE of VAL-A subjects."""
import numpy as np
from math import factorial
from .moments import mono

LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.)


def penalty(A):
    """diagonal weight: ||T_r||_F^2 = sum_a c_a^2 / multinomial(a)"""
    return np.array([0. if a.sum() == 0 else np.prod([factorial(x) for x in a]) / factorial(a.sum()) for a in A])


class Trials:
    """per-subject stimulus designs, padded; w: (3, n, T) masks all / half A / half B"""
    def __init__(self, bl, xb, halves, ids):
        row = np.where(np.isin(bl.ids, ids))[0]; n, T = len(row), int(bl.count[row].max()); self.P = np.zeros((n, T, xb.b)); self.y = np.zeros((n, T)); self.w = np.zeros((3, n, T)); self.binary = bl.binary; self.row = row
        for i, r in enumerate(row):
            s = slice(bl.start[r], bl.start[r] + bl.count[r]); c = bl.count[r]; self.P[i, :c] = xb.phi(bl.X[s]); self.y[i, :c] = bl.Y[s]; self.w[0, i, :c] = 1; self.w[1, i, :c] = halves[s] == 0; self.w[2, i, :c] = halves[s] == 1
        if not self.binary: self.suff = [(np.einsum("ntb,nt,ntc->nbc", self.P, w, self.P, optimize=True), np.einsum("ntb,nt->nb", self.P, w * self.y)) for w in self.w]
    def stats(self, B, q, ix):
        """gradient and curvature of the log-likelihood w.r.t. the subject coefficient vectors B (n,b)"""
        if not self.binary: G, g = self.suff[q][0][ix], self.suff[q][1][ix]; return g - np.einsum("nbc,nc->nb", G, B), G
        P, w = self.P[ix], self.w[q][ix]; p = 1 / (1 + np.exp(-np.clip(np.matmul(P, B[..., None])[..., 0], -30, 30))); v = np.maximum(p * (1 - p), 1e-6) * w
        return np.matmul((w * (self.y[ix] - p))[:, None], P)[:, 0], np.matmul((P * v[..., None]).transpose(0, 2, 1), P)
    def loss(self, B, q=0):
        w = self.w[q]; eta = np.matmul(self.P, B[..., None])[..., 0]; l = np.logaddexp(0, eta) - self.y * eta if self.binary else (self.y - eta) ** 2; return float((w * l).sum() / w.sum())


def fit(tr, V, D, lam, q=0, sw=None, C0=None, newton=12, tol=1e-7, ix=None):
    """-> coefficients C (monomials, b), monomial exponents.  sw: subject weights (local regression)."""
    ix = np.arange(len(V)) if ix is None else ix; M, A = mono(V[ix], D); m, b = M.shape[1], tr.P.shape[2]; sw = np.ones(len(ix)) if sw is None else sw; n = float((tr.w[q][ix].sum(1) * sw).sum()); pen = np.kron(lam * penalty(A) + 1e-6 * (A.sum(1) == 0), np.ones(b)) * n * (.25 if tr.binary else 1.); C = np.zeros((m, b)) if C0 is None else C0.copy(); it = 0
    for it in range(newton if tr.binary else 1):
        g, G = tr.stats(M @ C, q, ix); gr = (M.T @ (g * sw[:, None])).ravel() - pen * C.ravel(); MM = (M[:, :, None] * M[:, None, :] * sw[:, None, None]).reshape(len(ix), -1); H = (MM.T @ G.reshape(len(ix), -1)).reshape(m, m, b, b).transpose(0, 2, 1, 3).reshape(m * b, m * b); H[np.diag_indices(m * b)] += pen
        d = np.linalg.solve(H, gr); d *= min(1., 10 / max(np.abs(d).max(), 1e-12)); C += d.reshape(m, b)
        if np.abs(d).max() < tol: break
    return C, A, it + 1


def choose_lambda(tr, V, va, Vva, D):
    out = []; C = None
    for lam in LAMS[::-1]: C, A, _ = fit(tr, V, D, lam, C0=C); out.append(va.loss(mono(Vva, D)[0] @ C))
    out = out[::-1]; return LAMS[int(np.argmin(out))], out


def halves_of(bl, seed):
    from .subject_features import halves
    return halves(bl.count, seed)


def state(kind, V, tr, xb, seed, lam=None, va=None, Vva=None, n_anchor=512, n_local=128):
    """glmD  : global surface of total latent degree D, derivatives at TRAIN anchors                              (DM-C)
    lglmM : kernel-weighted local quadratic surface around anchor subjects, M x 4 x (number of latent terms) neighbours (DM-D)
    suffix x: cross-fitted over disjoint trial halves.  Same State as moments.state, on the link scale."""
    from .moments import derivs, assemble
    x = kind.endswith("x"); base = kind[:-1] if x else kind; qs = (1, 2) if x else (0,); sc = np.sqrt(V.var(0).mean()); W = V / sc; n, k = W.shape; g = np.random.default_rng([seed, 51]); anc = np.sort(g.choice(n, min(n_anchor, n), replace=False)); info = {}
    if base.startswith("glm"):
        D = int(base[3:])
        if lam is None: lam, path = choose_lambda(tr, W, va, Vva / sc, D); info["val"] = path
        fits = [fit(tr, W, D, lam, q) for q in qs]; info.update(lam=lam, iters=fits[0][2]); dv = lambda o: [derivs(W[anc], A, C, o) for C, A, _ in fits]; st = assemble(xb, dv(1), dv(2) if D >= 2 else None, dv(3) if D >= 3 else None)
    elif base.startswith("lglm"):
        q0 = 1 + k + k * (k + 1) // 2; m = min(int(base[4:]) * 4 * q0, n // 2); lam = 1e-4 if lam is None else lam; G = [[] for _ in qs]; H = [[] for _ in qs]; C0 = [None] * len(qs); ess = []
        for a in anc[:n_local] if len(anc) <= n_local else np.sort(g.choice(anc, n_local, replace=False)):
            d = np.linalg.norm(W - W[a], axis=1); ix = np.argpartition(d, m)[:m]; h = d[ix].max(); w = (1 - (d[ix] / h) ** 2) ** 2; ess.append(w.sum() ** 2 / (w ** 2).sum())
            for i, q in enumerate(qs): C, A, _ = fit(tr, (W - W[a]) / h, 2, lam, q, sw=w, ix=ix); z = np.zeros((1, k)); G[i].append(derivs(z, A, C, 1)[0] / h); H[i].append(derivs(z, A, C, 2)[0] / h ** 2)
        st = assemble(xb, [np.array(v) for v in G], [np.array(v) for v in H]); info.update(neighbours=m, ess=float(np.median(ess)))
    else: raise ValueError(kind)
    info["curv"] = float(np.abs(st["l2"]).sum() / (np.abs(st["l2"]).sum() + abs(np.trace(st["JT"])))) if "l2" in st else 0.; info["neg2"] = float(-st["l2"][st["l2"] < 0].sum() / np.abs(st["l2"]).sum()) if "l2" in st else 0.; st["curv"] = np.array(info["curv"]); return st, info
