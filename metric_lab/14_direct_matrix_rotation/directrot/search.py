"""Blind search on O(k) for ALL metrics of one State at once.  A shared Haar library is scored by every metric; each metric's best distinct
starts are then refined by Givens coordinate descent (spans 45..0.5 deg), with the features of all metrics' candidates computed in one batch.
k = 2 uses a dense 0-90 degree grid.  Nothing here sees T, R* or any recovery value."""
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from .incremental import Inc, SUPPORTED
BUDGET = {"P": {3: (1000, 3), 4: (2000, 4), 6: (8000, 6)}, "S0": {3: (2000, 8), 4: (4000, 8), 6: (20000, 20)}}
SPANS = (45., 15., 5., 1.5, .5)


def haar(k, n, seed):
    Q, R = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, k, k))); return Q * np.sign(np.einsum("nii->ni", R))[:, None, :]
def d_sp(Q): A = np.abs(Q); r, c = linear_sum_assignment(-A); k = len(Q); return float(np.sqrt(max(2 * k - 2 * A[r, c].sum(), 0) / (2 * k)))
def rot_rows(Q, i, j, t):
    """left-multiply each Q[m] by Givens(i,j,t[m,a]) -> (m,a,k,k)"""
    c, s = np.cos(t)[..., None], np.sin(t)[..., None]; O = np.repeat(Q[:, None], t.shape[1], 1); O[:, :, i] = c * Q[:, None, i] - s * Q[:, None, j]; O[:, :, j] = s * Q[:, None, i] + c * Q[:, None, j]; return O


def slice_F(F, s): o = {k: (v[s] if isinstance(v, np.ndarray) and v.ndim else v) for k, v in F.items()}; o["n"] = s.stop - s.start; return o


def score_all(B, Rs, ids, need=None, chunk=1000): return np.concatenate([(lambda F: np.stack([np.nan_to_num(B.eval(m, F), nan=np.inf) for m in ids]))(B.F(Rs[i:i + chunk], need)) for i in range(0, len(Rs), chunk)], 1)


def run(B, k, seed, budget="P", ids=None):
    """search all metrics, grouped by required blocks; results in the order of ids"""
    ids = list(ids or B.ids); g = {}
    for i, m in enumerate(ids): g.setdefault(tuple(sorted(B.reg[m][1])), []).append(i)
    out = {}; n = 0
    for need, ix in g.items():
        r = _run(B, k, seed, budget, [ids[i] for i in ix], need); n += r["n"]
        for q in ("R", "f", "spread", "conv"): out.setdefault(q, np.zeros((len(ids),) + r[q].shape[1:], r[q].dtype))[ix] = r[q]
    return dict(out, ids=ids, n=n)


def _run(B, k, seed, budget, ids, need, sweeps=6, grid=13):
    M = len(ids)
    if k == 2:
        a = np.linspace(0, np.pi / 2, 901); Q = np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], 1); V = score_all(B, Q, ids, need); j = V[:, :-1].argmin(1); per = V[:, :-1]
        loc = [np.where((v < np.roll(v, 1)) & (v <= np.roll(v, -1)))[0] for v in per]; nf = 4; R = np.tile(np.eye(2), (M, nf, 1, 1)); f = np.full((M, nf), np.inf)
        for m in range(M):
            o = np.unique(np.r_[loc[m], j[m]]); o = o[np.argsort(per[m][o], kind="stable")][:nf]; R[m, :len(o)] = Q[o]; f[m, :len(o)] = per[m][o]; R[m, len(o):], f[m, len(o):] = R[m, 0], f[m, 0]
        s = np.argsort(f, 1, kind="stable"); spread = np.quantile(V, .95, 1) - V.min(1); return dict(ids=ids, R=np.take_along_axis(R, s[..., None, None], 1), f=np.take_along_axis(f, s, 1), spread=spread, n=901, conv=np.ones((M, nf), bool))
    n0, nr = BUDGET[budget][k]; Q0 = np.concatenate([np.eye(k)[None], haar(k, n0, [seed, 77, k])]); V = score_all(B, Q0, ids, need); spread = np.quantile(V, .95, 1) - V.min(1); start = np.zeros((M, nr), int)
    for m in range(M):
        keep = []
        for i in np.argsort(V[m], kind="stable")[:200]:
            if all(d_sp(Q0[i] @ Q0[q].T) > .05 for q in keep): keep.append(i)
            if len(keep) == nr: break
        start[m] = (keep * nr)[:nr]
    R = np.zeros((M, nr, k, k)); f = np.zeros((M, nr)); conv = np.zeros((M, nr), bool); pairs = list(itertools.combinations(range(k), 2)); cnt = len(Q0)
    fast = getattr(B, "state", None) is not None and set(need) <= SUPPORTED
    for r in range(nr):
        Q = Q0[start[:, r]].copy(); fv = V[np.arange(M), start[:, r]].copy(); live = np.arange(M); inc = Inc(B.state, Q, need) if fast else None
        for sp in SPANS:
            ang = np.deg2rad(np.linspace(-sp, sp, grid)); live = np.arange(M)
            for sw in range(sweeps):
                before = fv[live].copy()
                for i, j in pairs:
                    if fast:
                        F = inc.trial(live, i, j, ang); F["curv"] = B.curv; F["n"] = len(live) * grid; F.update(B.scal); val = np.stack([np.nan_to_num(B.eval(ids[m], slice_F(F, slice(q * grid, (q + 1) * grid))), nan=np.inf) for q, m in enumerate(live)]); cnt += grid; b = val.argmin(1); z = np.arange(len(live)); imp = val[z, b] < fv[live] - 1e-12 * np.abs(fv[live])
                        if imp.any(): inc.commit(live[imp], i, j, ang[b[imp]]); fv[live[imp]] = val[z, b][imp]
                        continue
                    C = rot_rows(Q[live], i, j, np.tile(ang, (len(live), 1))); F = B.F(C.reshape(-1, k, k), need); val = np.stack([np.nan_to_num(B.eval(ids[m], slice_F(F, slice(q * grid, (q + 1) * grid))), nan=np.inf) for q, m in enumerate(live)]); cnt += grid; b = val.argmin(1); z = np.arange(len(live)); imp = val[z, b] < fv[live] - 1e-12 * np.abs(fv[live])
                    Q[live[imp]] = C[z, b][imp]; fv[live[imp]] = val[z, b][imp]
                moved = fv[live] < before - 1e-7 * np.maximum(np.abs(before), 1e-9); live = live[moved]
                if not len(live): break
        if fast: Q = inc.Q
        conv[:, r] = ~np.isin(np.arange(M), live); u, _, vt = np.linalg.svd(Q); R[:, r] = u @ vt; f[:, r] = fv
    o = np.argsort(f, 1, kind="stable"); return dict(ids=ids, R=np.take_along_axis(R, o[..., None, None], 1), f=np.take_along_axis(f, o, 1), spread=spread, n=cnt, conv=np.take_along_axis(conv, o, 1))
