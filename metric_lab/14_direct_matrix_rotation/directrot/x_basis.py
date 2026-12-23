"""Stimulus basis: polynomials of TRAIN-standardised X, whitened on the pooled TRAIN rows (E phi phi^T = I).
One rule for every data set: the largest total degree <= 4 with at most 30 terms.  All quantities used later (OLS / ridge in the whitened
space, derivative Grams) do not depend on the column order of X."""
import itertools
import numpy as np


def exponents(p, cap=30, dmax=4):
    best = None
    for d in range(1, dmax + 1):
        A = [a for a in itertools.product(range(d + 1), repeat=p) if sum(a) <= d]
        if len(A) > cap and best is not None: break
        best = A
    return np.array(sorted(best, key=lambda a: (sum(a), tuple(-x for x in a))))


class XBasis:
    def __init__(self, Xtrain, seed=14, n=200000, clusters=24, n_panel=4000):
        g = np.random.default_rng([seed, 1]); X = Xtrain if len(Xtrain) <= n else Xtrain[g.choice(len(Xtrain), n, replace=False)]
        self.m, self.s = X.mean(0), X.std(0); self.A = exponents(X.shape[1]); S = self.std(X); P = self._mono(S); ev, U = np.linalg.eigh(P.T @ P / len(P))
        ok = ev > 1e-7 * ev.max(); self.W = (U[:, ok] / np.sqrt(ev[ok]))[:, ::-1]; self.b = self.W.shape[1]; self.p = X.shape[1]
        u = np.unique(S, axis=0); pan = u if len(u) <= n_panel else S[:n_panel]; self.panel = pan
        Ph = self.phi_std(pan); self.mean = self.phi_std(S).mean(0)
        self.D = np.stack([(lambda d: d.T @ d / len(d))(self._dmono(pan, j) @ self.W) for j in range(self.p)])              # E (d phi/d x_j)(...)^T
        from scipy.cluster.vq import kmeans2
        K = min(clusters, len(u)); c, lab = kmeans2(pan, K, minit="++", seed=np.random.default_rng([seed, 2])); rep = np.array([pan[np.argmin(((pan - q) ** 2).sum(1))] for q in c]); self.C = self.phi_std(np.unique(rep, axis=0))
        self.Q = np.linalg.qr(np.linalg.pinv(self.W))[0][:, :self.b]                                                         # phi @ Q: degree-ordered Gram-Schmidt of the stimulus monomials (column 0 = constant)
        self.cov = np.eye(self.b) - 0                                                                                        # E phi phi^T on pooled TRAIN rows
    def std(self, X): return (X - self.m) / self.s
    def _mono(self, S): 
        pw = np.stack([S ** d for d in range(self.A.max() + 1)], 0); out = np.ones((len(S), len(self.A)))
        for j in range(S.shape[1]): out *= pw[self.A[:, j], :, j].T
        return out
    def _dmono(self, S, j):
        B = self.A.copy(); c = B[:, j].astype(float); B[:, j] = np.maximum(B[:, j] - 1, 0); pw = np.stack([S ** d for d in range(self.A.max() + 1)], 0); out = np.ones((len(S), len(B))) * c
        for q in range(S.shape[1]): out *= pw[B[:, q], :, q].T
        return out
    def phi_std(self, S): return self._mono(S) @ self.W
    def phi(self, X): return self.phi_std(self.std(X))
