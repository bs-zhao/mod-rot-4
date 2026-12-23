"""From (V, F) to rotation-ready States.  V: subjects x k latent (fixed frame, centred), F: subjects x b response features (all, half A, half B).
mom  : raw Wick-corrected response moments  E[v F], E[(vv'-Cov)F], E[(vvv - sym v Cov)F]   (no function fitted)
polD : least squares of F on all latent monomials of total degree <= D; gradients / Hessians evaluated at TRAIN subjects
loc  : kernel-weighted local quadratic regression of F on v at anchor subjects (nearest neighbours in the rotation-invariant metric)
Halves give cross-fitted energies (product of two independent trial halves); the plain version uses all trials."""
import itertools
import numpy as np
from .tensor import kernel, sym_index, normal_part


def mono(V, D):
    k = V.shape[1]; A = np.array(sorted([a for a in itertools.product(range(D + 1), repeat=k) if sum(a) <= D], key=lambda a: (sum(a), tuple(-x for x in a)))); pw = np.stack([V ** d for d in range(D + 1)], 0)
    P = np.ones((len(V), len(A)))
    for j in range(k): P *= pw[A[:, j], :, j].T
    return P, A


def derivs(Vp, A, C, order):
    """C: (P,b) coefficients of monomials A; derivative tensors at points Vp: (n, k^order, b)"""
    k = Vp.shape[1]; D = A.max(); pw = np.stack([Vp ** d for d in range(D + 1)], 0); out = np.zeros((len(Vp),) + (k,) * order + (C.shape[1],)); I, _ = sym_index(k, order)
    for idx in I:
        B = A.copy(); c = np.ones(len(A))
        for j in idx: c = c * B[:, j]; B[:, j] = np.maximum(B[:, j] - 1, 0)
        P = np.ones((len(Vp), len(A))) * c
        for j in range(k): P *= pw[B[:, j], :, j].T
        v = P @ C
        for pm in set(itertools.permutations(idx)): out[(slice(None),) + pm] = v
    return out


def wls(P, F, w=None, lam=1e-12):
    Q = P if w is None else P * w[:, None]; G = Q.T @ P; s = np.sqrt(np.maximum(np.diag(G), 1e-300)); G = G / s[:, None] / s + lam * np.eye(len(G)); return np.linalg.solve(G, (Q.T @ F) / s[:, None]) / s[:, None]


def assemble(xb, g, h=None, t=None):
    """g/h/t: list of one (naive) or two (cross-fitted) derivative tensors (n,k..,b) -> State"""
    a, c = g[0], g[-1]; sym = lambda M: (M + np.swapaxes(M, -1, -2)) / 2; J = lambda D: sym(np.einsum("nib,bd,njd->ij", a, D, c, optimize=True) / len(a)); m = np.outer(xb.mean, xb.mean)
    S = dict(J=np.stack([J(D) for D in xb.D]), JC=sym(np.einsum("nib,cb,cd,njd->cij", a, xb.C, xb.C, c, optimize=True) / len(a)), JM=J(m), JT=J(np.eye(xb.b)), JB=np.stack([J(np.outer(q, q)) for q in xb.Q.T[1:]]))
    if h is not None: S["HB"] = np.moveaxis((h[0] + h[-1]).mean(0) / 2, -1, 0); S["H2"], S["l2"] = kernel(h[0], h[-1]); S["H2m"], S["l2m"] = kernel((h[0] @ xb.mean)[..., None], (h[-1] @ xb.mean)[..., None]); gm = (a + c) / 2; S["H2n"], S["l2n"] = kernel(normal_part(gm, h[0]), normal_part(gm, h[-1]))
    if t is not None: S["H3"], S["l3"] = kernel(t[0], t[-1])
    return S


def state(kind, V, F, xb, seed, n_anchor=512):
    """kind e.g. 'mom', 'pol2', 'pol3x', 'loc4x' (x = cross-fitted halves)"""
    if kind.endswith("a"):                                                                   # first order / total curvature from all trials, normal curvature cross-fitted, with its blind reliability
        st, info = state(kind[:-1], V, F, xb, seed, n_anchor); sx, ix = state(kind[:-1] + "x", V, F, xb, seed, n_anchor); st["H2n"], l0, st["l2n"], H0 = sx["H2n"], st["l2n"], sx["l2n"], st["H2n"]
        K = lambda H, l: np.einsum("ijr,r,klr->ijkl", H, l, H, optimize=True); A, B = K(H0, l0), K(st["H2n"], st["l2n"]); st["rho"] = np.array(max((A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum()), 0) ** 2); info["rho"] = float(st["rho"]); return st, info
    x = kind.endswith("x"); base = kind.removesuffix("x").removesuffix("r"); Fs = [F[1], F[2]] if x else [F[0]]; sc = np.sqrt(V.var(0).mean()); W = V / sc; n, k = W.shape; g = np.random.default_rng([seed, 51]); anc = np.sort(g.choice(n, min(n_anchor, n), replace=False)); info = {}
    if base == "mom":
        W = W - W.mean(0); S2 = W.T @ W / n; G, H, T = [], [], []
        for f in Fs:
            f = f - f.mean(0); G.append((W.T @ f / n)[None]); H.append((np.einsum("ni,nj,nb->ijb", W, W, f, optimize=True) / n)[None])
            t = np.einsum("ni,nj,nl,nb->ijlb", W, W, W, f, optimize=True) / n; m1 = W.T @ f / n; t = t - np.einsum("ij,lb->ijlb", S2, m1) - np.einsum("il,jb->ijlb", S2, m1) - np.einsum("jl,ib->ijlb", S2, m1); T.append(t[None])
        st = assemble(xb, G, H, T)
    elif base.startswith("pol"):
        D = int(base[3:]); P, A = mono(W, D); C = [wls(P, f) for f in Fs]; st = assemble(xb, [derivs(W[anc], A, c, 1) for c in C], [derivs(W[anc], A, c, 2) for c in C] if D >= 2 else None, [derivs(W[anc], A, c, 3) for c in C] if D >= 3 else None)
        if kind.endswith("rx"):                                                             # DM-F: latent posterior covariance from independent trial halves
            from scipy.cluster.vq import kmeans2
            Fm = derivs(W, A, (C[0] + C[-1]) / 2, 1); Gm = np.einsum("nib,njb->nij", Fm, Fm, optimize=True); Gm = Gm + 1e-3 * np.trace(Gm, axis1=1, axis2=2)[:, None, None] * np.eye(k); dl = [np.linalg.solve(Gm, np.einsum("nib,nb->ni", Fm, f - P @ c)[..., None])[..., 0] for f, c in zip(Fs, C)]
            nc = int(np.clip(n // 60, 2, 32)); lab = kmeans2(W, nc, minit="++", seed=np.random.default_rng([seed, 71]))[1]; M = [dl[0][lab == q].T @ dl[1][lab == q] / (lab == q).sum() for q in range(nc) if (lab == q).sum() >= 30]; st["PD"] = np.stack([(m + m.T) / 2 for m in M])
        info["r2"] = float(1 - sum(((f - P @ c) ** 2).sum() for f, c in zip(Fs, C)) / sum(((f - f.mean(0)) ** 2).sum() for f in Fs))
    elif base.startswith("loc"):
        mult = int(base[3:]); q = 1 + k + k * (k + 1) // 2; m = min(mult * 4 * q, n // 2); anc = anc[:128]; G = [[] for _ in Fs]; H = [[] for _ in Fs]; ess = []
        for a in anc:
            d = np.linalg.norm(W - W[a], axis=1); ix = np.argpartition(d, m)[:m]; h = d[ix].max(); w = (1 - (d[ix] / h) ** 2) ** 2; ess.append(w.sum() ** 2 / (w ** 2).sum()); P, A = mono((W[ix] - W[a]) / h, 2)
            for i, f in enumerate(Fs): c = wls(P, f[ix], w); z = np.zeros((1, k)); G[i].append(derivs(z, A, c, 1)[0] / h); H[i].append(derivs(z, A, c, 2)[0] / h ** 2)
        st = assemble(xb, [np.array(q) for q in G], [np.array(q) for q in H]); info.update(neighbours=m, ess=float(np.median(ess)))
    else: raise ValueError(kind)
    info["curv"] = float(np.abs(st["l2"]).sum() / (np.abs(st["l2"]).sum() + abs(np.trace(st["JT"])))) if "l2" in st else 0.; info["neg2"] = float(-st["l2"][st["l2"] < 0].sum() / np.abs(st["l2"]).sum()) if "l2" in st else 0.
    st["curv"] = np.array(info["curv"]); return st, info
