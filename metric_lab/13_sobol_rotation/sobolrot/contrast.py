"""E05 finite-amplitude contrasts (README 4/E05), derivative-free.  Batch C.

A degree-3 polynomial in w = (V - a)/h is fitted by least squares to function VALUES on a ball of radius RHO around each
anchor, for every X row x and for the stepped rows x +- delta e_j.  Under U = R V the contrasts along the rotated axes r_i are
    slope   s_i  = [f(a + h r_i) - f(a - h r_i)] / 2
    self    c_ii =  f(a + h r_i) - 2 f(a) + f(a - h r_i)
    mixed   c_ij = [f(++) - f(+-) - f(-+) + f(--)] / 2       at a + h (+-r_i +- r_j)/sqrt(2)      (all points at radius h)
so that for a quadratic f, c = h^2 R H R^T and sum_ij c_ij^2 is rotation invariant.  Each contrast is linear in the polynomial
coefficients, hence every energy is a quadratic form in a fixed P x P Gram matrix and one rotation costs O(k^2 P) -- no decoder call.
Blocks: DG[i]=E s_i^2 ; DGC[i]=E (mean_x s_i)^2 ; DD[i,j]=E c_ij^2 ;
DX[i,j]=E [(s_i(x+)-s_i(x-))/dx_j]^2  (finite step in standardised x_j, clipped to the panel range of column j);
DXR[i,j]=variance of s_i explained by column j's own linear+quadratic PARTIAL regression terms (no Gram-Schmidt column order)."""
import itertools
import numpy as np
from sobolrot.pce import multi_indices, design

RHO, DEG, DELTA = 1.3, 3, 0.25


def ball(k, n, seed, tag):
    from scipy.stats import qmc, norm
    Z = np.clip(qmc.Sobol(k + 1, scramble=True, seed=np.random.default_rng([seed, 13, 91, tag])).random(n), 1e-12, 1 - 1e-12)
    G = norm.ppf(Z[:, :k])
    return G / np.linalg.norm(G, axis=1, keepdims=True) * RHO * Z[:, k:] ** (1. / k)


def stepped_rows(Xs):
    """[x] + [x+ , x-] per column; step clipped to the observed panel range; returns rows (1+2p, m, p) and dx (p, m)."""
    lo, hi = Xs.min(0), Xs.max(0); out = [Xs]; dx = []
    for j in range(Xs.shape[1]):
        a, b = Xs.copy(), Xs.copy(); a[:, j] = np.minimum(a[:, j] + DELTA, hi[j]); b[:, j] = np.maximum(b[:, j] - DELTA, lo[j])
        out += [a, b]; dx.append(a[:, j] - b[:, j])
    return np.stack(out), np.array(dx)


def partial_weights(Xs):
    """(p, m, 2): W[j] maps panel values y(x) to the two partial-regression component scores of column j, scaled so that
    squared scores equal explained variance of that component (linear, and square residualised on its own linear term)."""
    m, p = Xs.shape; L = (Xs - Xs.mean(0)); L = L / np.maximum(L.std(0), 1e-12); cols = [np.ones(m)]; own = []
    for j in range(p):
        q = L[:, j] ** 2; q = q - q.mean(); q = q - L[:, j] * (q @ L[:, j]) / m; s = q.std()
        cur = [len(cols)]; cols.append(L[:, j])
        if s > 1e-6: cur.append(len(cols)); cols.append(q / s)
        own.append(cur)
    Pinv = np.linalg.pinv(np.column_stack(cols), rcond=1e-8); W = np.zeros((p, m, 2))
    for j, cur in enumerate(own):
        for t, c in enumerate(cur): W[j, :, t] = Pinv[c]
    return W


def build(evalf, anchors, h, Xs, k, seed, fit_mult=8, val_mult=2):
    """evalf(Vpts, s) -> n x m values at stepped-row set s (0 = original rows).  Returns Gram matrices and fit error."""
    A = multi_indices(k, DEG); P = len(A); p = Xs.shape[1]; m = len(Xs); _, dx = stepped_rows(Xs); Wr = partial_weights(Xs)
    Wf, Wv = ball(k, fit_mult * P, seed, 1), ball(k, val_mult * P, seed, 2)
    pin = np.linalg.pinv(design(Wf / RHO, A, "legendre")); Pv = design(Wv / RHO, A, "legendre")
    K0 = np.zeros((P, P)); KC = np.zeros((P, P)); KX = np.zeros((p, P, P)); KR = np.zeros((p, P, P)); num = den = 0.
    for a, ha in zip(anchors, h):
        pts = a + ha * Wf; C = pin @ evalf(pts, 0); Yv = evalf(a + ha * Wv, 0)
        num += ((Pv @ C - Yv) ** 2).sum(); den += ((Yv - Yv.mean(0)) ** 2).sum()
        K0 += C @ C.T / m; cm = C.mean(1); KC += np.outer(cm, cm)
        for j in range(p):
            ok = dx[j] > 1e-9
            if ok.any():
                Dj = (pin @ (evalf(pts, 1 + 2 * j) - evalf(pts, 2 + 2 * j)))[:, ok] / dx[j][ok]; KX[j] += Dj @ Dj.T / m
            S = C @ Wr[j]; KR[j] += S @ S.T
    n = len(anchors)
    return dict(A=A, K0=K0 / n, KC=KC / n, KX=KX / n, KR=KR / n), float(num / max(den, 1e-300))


class ContrastEngine:
    """Rotation -> blocks.  Several scales: every block is normalised by its Haar-mean total, then averaged."""

    def __init__(self, grams, haar):
        self.g = grams; self.k = k = grams[0]["A"].shape[1]; self.memo = {}
        self.pairs = list(itertools.combinations(range(k), 2)); E = np.eye(k); pts = [np.zeros(k)] + list(E) + list(-E); r = np.sqrt(.5)
        for i, j in self.pairs: pts += [r * (E[i] + E[j]), r * (E[i] - E[j]), r * (-E[i] + E[j]), -r * (E[i] + E[j])]
        self.pts = np.array(pts)
        self.norm = [None] * len(grams); raw = [[self._one(g, R) for R in haar] for g in grams]
        self.norm = [{b: max(float(np.mean([f[b].sum() for f in fs])), 1e-300) for b in fs[0]} for fs in raw]
        # fixed (rotation-independent) curvature share used by the adaptive fusions
        self.curv = float(np.mean([n["DD"] / (n["DD"] + n["DG"]) for n in self.norm]))

    def _one(self, g, R):
        k = self.k; Phi = design(self.pts @ R / RHO, g["A"], "legendre")
        s = (Phi[1:1 + k] - Phi[1 + k:1 + 2 * k]) / 2; c = Phi[1:1 + k] + Phi[1 + k:1 + 2 * k] - 2 * Phi[0]
        q = lambda v, K: np.maximum(np.einsum("ia,ia->i", v @ K, v), 0)
        DD = np.diag(q(c, g["K0"]))
        if self.pairs:
            B = Phi[1 + 2 * k:].reshape(len(self.pairs), 4, -1); e = q((B[:, 0] - B[:, 1] - B[:, 2] + B[:, 3]) / 2, g["K0"])
            for (i, j), v in zip(self.pairs, e): DD[i, j] = DD[j, i] = v
        qq = lambda K: np.maximum(np.einsum("ia,jab,ib->ij", s, K, s, optimize=True), 0)
        return dict(DG=q(s, g["K0"]), DGC=q(s, g["KC"]), DD=DD, DX=qq(g["KX"]), DXR=qq(g["KR"]))

    def F(self, R):
        key = R.tobytes()
        if key not in self.memo:
            if len(self.memo) > 20000: self.memo.clear()
            fs = [self._one(g, R) for g in self.g]
            F = {b: sum(f[b] / n[b] for f, n in zip(fs, self.norm)) / len(fs) for b in fs[0]}; F["curv"] = self.curv
            self.memo[key] = F
        return self.memo[key]


# ---------------------------------------------------------------- metrics (one registry for all models; smaller = simpler)
nz = lambda v: v / (v.sum() + 1e-300)
def soft(v, c, n=None): return float(np.mean(v / (v + c / (n or v.size))))
def sl0(v, e): return float((v / (v + e * e)).sum())
def sl0m(v, lo=.01, hi=.2): return float((1 - np.log((v + hi ** 2) / (v + lo ** 2)) / (2 * np.log(hi / lo))).sum())
def rows(B, a, f):
    r = B.sum(1); ok = r > 1e-15 * max(r.sum(), 1e-300); w = r[ok] ** a
    return float(w @ np.array([f(nz(b)) for b in B[ok]]) / w.sum())
def ent(v): return float(-(v * np.log(np.maximum(v, 1e-300))).sum() / np.log(len(v))) if len(v) > 1 else 0.
def up(F): return nz(F["DD"])[np.triu_indices(len(F["DD"]))]
def self_(F): return soft(np.diag(nz(F["DD"])), .01, F["DD"].size)
def mixed(F): return soft(nz(F["DD"])[np.triu_indices(len(F["DD"]), 1)], .01, F["DD"].size)


def registry():
    M = {}
    for b in ("DX", "DXR"):
        e02 = lambda F, b=b: rows(F[b], 1., lambda v: soft(v, .03)); gl = lambda F, b=b: soft(nz(F[b]).ravel(), .03)
        rw = lambda F, e=e02, g=gl: .75 * e(F) + .25 * g(F); col = lambda F, b=b: rows(F[b].T, 0., lambda v: soft(v, .03))
        M.update({f"T.{b}.E02": e02, f"T.{b}.GL": gl, f"T.{b}.RWGL": rw, f"T.{b}.COL0": col,
                  f"T.{b}.COL.5ent": lambda F, b=b: rows(F[b].T, .5, ent), f"T.{b}.LQ.1": lambda F, b=b: float((nz(F[b]) ** .1).mean()),
                  f"T.{b}.SL0.01": lambda F, b=b: sl0(nz(F[b]), .01), f"T.{b}.SL0.03": lambda F, b=b: sl0(nz(F[b]), .03),
                  f"T.{b}.SL0m": lambda F, b=b: sl0m(nz(F[b])),
                  f"T.{b}+DD.SL0.01": lambda F, b=b: sl0(nz(F[b]), .01) + sl0(up(F), .01),
                  f"T.{b}+DD.SL0.03": lambda F, b=b: sl0(nz(F[b]), .03) + sl0(up(F), .03),
                  f"T.{b}+DD.SL0m": lambda F, b=b: sl0m(nz(F[b])) + sl0m(up(F)),
                  f"T.{b}.GL+self": lambda F, g=gl: .5 * g(F) + .5 * self_(F)})
        for nm, u in (("GL", gl), ("COL0", col), ("RWGL", rw)):
            for part, pf in (("self", self_),) + ((("mixed", mixed),) if nm == "RWGL" else ()):
                M[f"T.{b}.{nm}+curv*{part}"] = lambda F, u=u, pf=pf: (u(F) + F["curv"] * pf(F)) / (1 + F["curv"])
    M["T.DX&DXR.RWGL"] = lambda F: .5 * M["T.DX.RWGL"](F) + .5 * M["T.DXR.RWGL"](F)
    M["T.DX&DXR.RWGL+curv*self"] = lambda F: (M["T.DX&DXR.RWGL"](F) + F["curv"] * self_(F)) / (1 + F["curv"])
    return M
