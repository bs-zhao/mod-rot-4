"""D0 route: known-answer recovery of the decoder correction, for continuous and binary responses, and rotation covariance of the basis."""
import sys, unittest; from pathlib import Path; from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sobolrot import common, d0                                                  # noqa: F401


def toy(cont, seed=0, n=700, t=80):
    r = np.random.default_rng(seed); z = r.standard_normal((n, 2)); x = r.standard_normal((n * t, 2)); s = np.repeat(np.arange(n), t)
    base = z[s, 0] * x[:, 0]; eta = base + .4 * z[s, 1] ** 2 - .3 * z[s, 0] * z[s, 1] * x[:, 1]        # the "decoder" misses the last two terms
    y = eta + .5 * r.standard_normal(len(eta)) if cont else (r.random(len(eta)) < 1 / (1 + np.exp(-eta))).astype(float)
    pl = SimpleNamespace(z=z, x=x, y=y, x_mean=np.zeros(2), x_std=np.ones(2), counts=np.full(n, t), starts=np.arange(n) * t, splits=dict(train=np.arange(500), validation=np.arange(500, 700)))
    def off(pl_, Xs, ids):
        row = np.concatenate([np.arange(i * t, i * t + t) for i in ids]); return row, np.repeat(np.arange(len(ids)), t), base[row], cont
    return pl, off


class D0(unittest.TestCase):
    def check(self, cont, tol):
        pl, off = toy(cont); old = d0.offsets; d0.offsets = off
        try: f = d0.fit(pl)
        finally: d0.offsets = old
        r = np.random.default_rng(5); W = r.standard_normal((40, 2)); X = r.standard_normal((7, 2)); g = lambda W, j: np.zeros((len(W), 7))
        got = d0.corrected(g, [X], np.zeros(2), np.ones(2), f)(W, 0); want = .4 * W[:, 1:] ** 2 - .3 * (W[:, 0] * W[:, 1])[:, None] * X[:, 1]
        self.assertLess(np.sqrt(np.mean((got - want) ** 2)) / want.std(), tol); self.assertLess(min(p["val"] for p in f["path"][1:]), f["path"][0]["val"])
    def test_continuous(self): self.check(True, .15)
    def test_binary(self): self.check(False, .4)


if __name__ == "__main__": unittest.main()
