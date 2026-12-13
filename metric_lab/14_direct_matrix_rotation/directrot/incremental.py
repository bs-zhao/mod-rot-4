"""Exact incremental features for Givens searches.  A rotation of axes (i, j) changes only the tensor slices that contain i or j, so the rotated
latent tensors of every candidate are kept and a whole angle grid is evaluated from those slices.  Same numbers as tensor.features."""
import numpy as np
from . import latent_distribution as ld
JT = {"UB": "JB", "UX": "J", "UC": "JC", "UM": "JM", "U": "JT", "JX": "J", "JCx": "JC", "PD": "PD", "HB": "HB"}; HT = {"UU": "2", "UUm": "2m", "UN": "2n"}; ROW = ("ZH", "ZS", "ZK"); FULL = ("JX", "JCx", "PD", "HB")
SUPPORTED = set(JT) | set(HT) | set(ROW)


def givens(T, i, j, c, s, ax):
    """rotate axis ax of T (m, g, ...) by per-(m,g) angles: rows i, j -> c i - s j, s i + c j   (in place)"""
    I = [slice(None)] * T.ndim; J = list(I); I[ax], J[ax] = i, j; I, J = tuple(I), tuple(J); a, b = T[I].copy(), T[J].copy(); sh = c.shape + (1,) * (a.ndim - 2); c, s = c.reshape(sh), s.reshape(sh); T[I] = c * a - s * b; T[J] = s * a + c * b


class Inc:
    def __init__(self, S, Q, need):
        self.S, self.need, self.Q = S, need, Q.copy(); k = Q.shape[1]; m = len(Q); self.k = k
        self.J = {n: np.matmul(np.matmul(Q[:, None], (S[n] if S[n].ndim == 3 else S[n][None])[None]), np.swapaxes(Q, 1, 2)[:, None]) for n in {JT[b] for b in need if b in JT}}                                    # (m, g, k, k)
        self.H = {h: np.moveaxis(np.matmul(np.matmul(Q[:, None], np.moveaxis(S["H" + h], -1, 0)[None]), np.swapaxes(Q, 1, 2)[:, None]), 1, -1) for h in {HT[b] for b in need if b in HT}}                          # (m, k, k, r)
        self.E = {h: (H ** 2) @ S["l" + h] for h, H in self.H.items()}; self.rows = [b for b in need if b in ROW]
        if self.rows: F = ld.features(S, Q, lambda b: b in self.rows); self.Z = {b: F[b] for b in self.rows}
    def trial(self, ix, i, j, ang):
        """features of Givens(i, j, ang) @ Q[ix]: batch (len(ix) * len(ang)) in the layout of tensor.features"""
        m, g, k = len(ix), len(ang), self.k; c, s = np.cos(ang), np.sin(ang); n = m * g; C, Sn = np.broadcast_to(c, (m, g)), np.broadcast_to(s, (m, g)); F = {}; B = {}
        for b in self.need:
            if b in JT:
                J = self.J[JT[b]][ix]
                if b in FULL: T = np.repeat(J[:, None], g, 1); givens(T, i, j, C, Sn, 3); givens(T, i, j, C, Sn, 4); F[b] = T.reshape((n,) + T.shape[2:]); continue
                d = np.einsum("mgii->mig", J); E = np.repeat(d[:, None], g, 1); a, q, x = d[:, i][:, None], d[:, j][:, None], J[:, :, i, j][:, None]; cc, ss, cs = (c * c)[None, :, None], (s * s)[None, :, None], (c * s)[None, :, None]
                E[:, :, i] = cc * a + ss * q - 2 * cs * x; E[:, :, j] = ss * a + cc * q + 2 * cs * x; E = E.reshape(n, k, -1); F[b] = E[..., 0] if b in ("UM", "U") else E
            elif b in HT:
                h = HT[b]; H, l = self.H[h][ix], self.S["l" + h]; E = np.repeat(self.E[h][ix][:, None], g, 1); hi, hj = H[:, i][:, None], H[:, j][:, None]; cv, sv = c[None, :, None, None], s[None, :, None, None]; A, D = cv * hi - sv * hj, sv * hi + cv * hj           # (m, g, k, r) rows i, j, right index still old
                ea, ed = (A ** 2) @ l, (D ** 2) @ l; cv, sv = cv[..., 0], sv[..., 0]; ii, jj, ij = cv * A[:, :, i] - sv * A[:, :, j], sv * D[:, :, i] + cv * D[:, :, j], sv * A[:, :, i] + cv * A[:, :, j]
                ea[:, :, i], ed[:, :, j] = (ii ** 2) @ l, (jj ** 2) @ l; ea[:, :, j] = ed[:, :, i] = (ij ** 2) @ l; E[:, :, i], E[:, :, j] = ea, ed; E[:, :, :, i], E[:, :, :, j] = ea, ed; F[b] = E.reshape(n, k, k)
        if self.rows:
            q = self.Q[ix]; a, d = q[:, i][:, None], q[:, j][:, None]; r = np.stack([c[None, :, None] * a - s[None, :, None] * d, s[None, :, None] * a + c[None, :, None] * d], 2).reshape(n, 2, k); z = ld.features(self.S, r, lambda b: b in self.rows)
            for b in self.rows: V = np.repeat(self.Z[b][ix][:, None], g, 1).reshape(n, k); V[:, [i, j]] = z[b]; F[b] = V
        return F
    def commit(self, ix, i, j, ang):
        """accept one angle per candidate"""
        c, s = np.cos(ang), np.sin(ang); C, D = c[:, None], s[:, None]; q = self.Q[ix]; a, b = q[:, i].copy(), q[:, j].copy(); q[:, i] = C * a - D * b; q[:, j] = D * a + C * b; self.Q[ix] = q
        for n, J in self.J.items(): T = J[ix]; cc, ss = np.repeat(C, T.shape[1], 1), np.repeat(D, T.shape[1], 1); givens(T, i, j, cc, ss, 2); givens(T, i, j, cc, ss, 3); J[ix] = T
        for h, H in self.H.items():
            T = H[ix][:, None]; givens(T, i, j, C, D, 2); givens(T, i, j, C, D, 3); H[ix] = T[:, 0]; self.E[h][ix] = (T[:, 0] ** 2) @ self.S["l" + h]
        if self.rows:
            z = ld.features(self.S, q[:, [i, j]], lambda b: b in self.rows)
            for b in self.rows: V = self.Z[b][ix]; V[:, [i, j]] = z[b]; self.Z[b][ix] = V
