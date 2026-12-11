"""Paths, frozen inputs (read-only reuse of the Lab 12 adapter), panels and caches.
All writes go to outputs/metric_lab/13_sobol_rotation/<run-id>/."""
import os, sys, json, hashlib
from pathlib import Path
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]
sys.path.insert(0, str(ROOT / "metric_lab/12_functional_structure"))
import numpy as np
import io_adapter as l12                      # read-only: load_pl, load_ev, path_for, prepare, frame, threshold
from wave2.common import sha256

MODELS = l12.MODELS
VARIANTS = ("s9", "s9_2")
OUTROOT = ROOT / "outputs/metric_lab/13_sobol_rotation"
threshold = l12.threshold
load_pl, load_ev, path_for, frame = l12.load_pl, l12.load_ev, l12.path_for, l12.frame

# Fixed measurement configuration (identical for all 30 models; README 7.1 P0/P1)
CONFIG = dict(
    G=dict(kind="hermite", D=4, scale=1.0, n_anchor=1),
    L=dict(kind="legendre", D=3, h_target=0.5, n_anchor=16, h_min_rule="report"),
    n_x_random=32, n_x_bank=128, fit_mult=8, val_mult=2, ridge=1e-8,
)


def code_digest():
    h = hashlib.sha256()
    for f in sorted(list((LAB / "sobolrot").glob("*.py")) + [LAB / "run.py"]):
        h.update(f.relative_to(ROOT).as_posix().encode()); h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def write_npz(path, **arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz"); np.savez_compressed(tmp, **arr); tmp.replace(path)


def write_json(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json"); tmp.write_text(json.dumps(d, indent=2, allow_nan=False, default=float), encoding="utf-8"); tmp.replace(path)


def atomic_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(".tmp.csv"); df.to_csv(t, index=False); t.replace(path)


def x_panel(pl, seed):
    """Complete observed X rows, never recombined columns. Fixed bank: pre-randomised subset
    (low fidelity) of the 500 rows; random design: one row from each of n random TRAIN subjects."""
    ids = np.asarray(pl.splits["train"], int)
    if pl.fixed_bank is not None:
        rng = np.random.default_rng([seed, 13, 2]); B = np.asarray(pl.fixed_bank, float)
        n = min(CONFIG["n_x_bank"], len(B)); X = B[np.sort(rng.choice(len(B), n, replace=False))]
    else:
        rng = np.random.default_rng([seed, 13, 3]); s = rng.choice(ids, CONFIG["n_x_random"], replace=True)
        ix = pl.starts[s] + np.array([rng.integers(pl.counts[i]) for i in s]); X = pl.x[ix]
    return X, (X - pl.x_mean) / pl.x_std


def anchor_ids(pl, seed, n):
    ids = np.asarray(pl.splits["train"], int)
    return np.sort(np.random.default_rng([seed, 13, 4]).choice(ids, n, replace=False))


def fit_points(kind, k, n, seed, tag):
    """Reference-measure points in normalised base coordinates w (scrambled Sobol QMC).
    hermite: N(0, I).  legendre: uniform in the ball of radius sqrt(k) (circumscribes every rotated unit cube)."""
    from scipy.stats import qmc, norm
    s = qmc.Sobol(k + 1, scramble=True, seed=np.random.default_rng([seed, 13, 11, tag]))
    Z = np.clip(s.random(n), 1e-12, 1 - 1e-12)
    G = norm.ppf(Z[:, :k])
    if kind == "hermite": return G
    r = np.sqrt(k) * Z[:, k] ** (1.0 / k)
    return G / np.linalg.norm(G, axis=1, keepdims=True) * r[:, None]


def cache_file(out, toy, arm, measure, variant, seed):
    return out / "cache" / arm / measure / toy / f"{variant}_i{seed}.npz"


def load_cache(path):
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(str(a["meta"]))
        return dict(C=a["C"], A=a["A"], psi=a["psi"], meta=meta)
