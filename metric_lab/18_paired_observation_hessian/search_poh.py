"""S0 search on shared libraries, with parallel scoring of independent starts."""
from itertools import combinations

from scipy.optimize import minimize_scalar

from common import np
from wave2.optimizers import BUDGET, SPANS, distinct_best, givens, haar, rel_dist


def angles(k, i, j, t):
    t = np.asarray(t)
    g = np.broadcast_to(np.eye(k), t.shape + (k, k)).copy()
    g[..., i, i] = g[..., j, j] = np.cos(t)
    g[..., j, i] = np.sin(t)
    g[..., i, j] = -g[..., j, i]
    return g


def library(k, seed):
    if k == 2:
        return angles(2, 0, 1, np.linspace(0, np.pi/2, 901))
    return np.concatenate((np.eye(k)[None], haar(k, BUDGET["S0"][k][0], np.random.default_rng([seed,77,k]))))


def batched_refine(L, Q):
    """Independent historical S0 refinements, scoring same-plane trials in a batch."""
    Q = Q.copy()
    k = Q.shape[-1]
    values = L(Q)
    spans = np.asarray(SPANS)
    step_index = np.zeros(len(Q), int)
    complete = np.zeros(len(Q), bool)
    rtol = 1e-9
    golden = (np.sqrt(5) - 1) / 2
    for sweep in range(30):
        take = np.flatnonzero(~complete)
        if not len(take):
            break
        start = values[take].copy()
        sub = Q[take].copy()
        s = np.deg2rad(spans[step_index[take]])
        grid = s[:, None] * np.linspace(-1., 1., 13)
        delta = s / 6
        for i, j in combinations(range(k), 2):
            def evaluate(t):
                g = angles(k, i, j, t)
                if t.ndim == 2:
                    return L((g @ sub[:, None]).reshape(-1, k, k)).reshape(t.shape)
                return L(g @ sub)
            v = evaluate(grid)
            ix = np.argmin(v, axis=1)
            t0 = grid[np.arange(len(take)), ix]
            f0 = v[np.arange(len(take)), ix]
            lo, hi = t0 - delta, t0 + delta
            a, b = hi - golden * (hi-lo), lo + golden * (hi-lo)
            fa, fb = evaluate(a), evaluate(b)
            for _ in range(8):
                lower = fa <= fb
                lo, hi = np.where(lower, lo, a), np.where(lower, b, hi)
                t = np.where(lower, hi - golden*(hi-lo), lo + golden*(hi-lo))
                f = evaluate(t)
                a, b, fa, fb = (np.where(lower, t, b), np.where(lower, a, t),
                                np.where(lower, f, fb), np.where(lower, fa, f))
            choose = np.argmin(np.column_stack((f0,fa,fb)), axis=1)
            ts, fs = (np.choose(choose, options) for options in ((t0,a,b),(f0,fa,fb)))
            improve = fs < values[take] - rtol*(np.abs(values[take])+1e-12)
            sub[improve] = angles(k,i,j,ts[improve]) @ sub[improve]
            values[take[improve]] = fs[improve]
        Q[take] = sub
        quiet = ~(values[take] < start - rtol*(np.abs(start)+1e-12))
        complete[take] = quiet & (step_index[take] == len(spans)-1)
        step_index[take] = np.minimum(step_index[take] + quiet, len(spans)-1)
    return Q, values


def solve(L, Q):
    values = L(Q)
    k = Q.shape[-1]
    if not np.isfinite(values).all():
        return "undefined", None, values
    if np.ptp(values) <= 1e-10 * max(1., np.abs(values).max()):
        return "flat", None, values
    if k == 2:
        a = np.linspace(0, np.pi/2, len(Q))
        mins = np.r_[0, len(Q)-1, 1 + np.flatnonzero((values[1:-1] <= values[:-2]) &
                                                   (values[1:-1] <= values[2:]))]
        order = mins[np.argsort(values[mins])[:12]]
        out = []
        for i in order:
            result = minimize_scalar(lambda x: L(angles(2,0,1,np.array([x])))[0],
                                     bounds=(a[max(0,i-1)], a[min(len(Q)-1,i+1)]),
                                     method="bounded", options={"xatol":1e-12})
            out.append(givens(2,0,1,result.x) if result.fun < values[i] else Q[i])
        out = np.stack(out)
        return "ok", out, values
    best = distinct_best(Q, values, BUDGET["S0"][k][1])
    out, _ = batched_refine(L, Q[best])
    return "ok", out, values


def select(model, metric, Q, train, va, vd):
    loss = lambda r: train.measure(metric, r)
    status, fin, curve = solve(loss, Q)
    if fin is None:
        return dict(status=status), {}, curve
    tr = loss(fin)
    a = va.measure(metric, fin)
    d = vd.measure(metric, fin)
    index = int(np.argmin(tr))
    r = fin[index]
    near = np.isfinite(d)
    dep = fin[int(np.argmin(np.where(near,d,np.inf)))] if near.any() else None
    control = va.measure(metric, Q)
    ref = float(np.median(control)) if np.isfinite(control).all() else None
    score = ((ref - float(a[index])) / max(float(np.std(control)), 1e-12)
             if ref is not None and np.isfinite(a[index]) else None)
    row = dict(status=status, train_loss=float(tr[index]), val_a_gain=score,
               val_d_train_R=float(d[index]) if np.isfinite(d[index]) else None,
               val_d_loss=float(np.nanmin(d)) if dep is not None else None,
               final_distance=rel_dist(r, dep) if dep is not None else None)
    arr = dict(train=r, finalists=fin, loss_train=tr, loss_val_a=a, loss_val_d=d)
    if dep is not None:
        arr["val_d"] = dep
    return row, arr, curve
