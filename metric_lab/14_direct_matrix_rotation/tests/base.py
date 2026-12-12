import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace
import numpy as np
from directrot import io, x_basis, subject_features, moments, tensor, metrics, search


def haar1(k, s): return search.haar(k, 1, s)[0]
def fake(fn, k=3, p=2, n=600, t=120, binary=False, seed=0, noise=.3, corr=False, dist="normal"):
    g = np.random.default_rng(seed); Z = g.standard_normal((n, k)) if dist == "normal" else g.uniform(-1.7, 1.7, (n, k)); Z = Z @ (np.eye(k) + .3 * np.eye(k, k=1)) if corr else Z; X = g.uniform(-1, 1, (n * t, p)); s = np.repeat(np.arange(n), t); e = fn(Z[s], X)
    Y = (g.random(len(e)) < 1 / (1 + np.exp(-e))).astype(float) if binary else e + noise * g.standard_normal(len(e)); ids = np.arange(n)
    return SimpleNamespace(Z=Z, X=X, Y=Y, sid=s, ids=ids, start=ids * t, count=np.full(n, t), train=ids[:int(.8 * n)], val_a=ids[int(.8 * n):int(.9 * n)], val_d=ids[int(.9 * n):], binary=binary, bank=None, k=k, p=p, eta=e)
