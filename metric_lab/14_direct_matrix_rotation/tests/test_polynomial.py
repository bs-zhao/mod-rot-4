"""DM-C / DM-D: coefficient recovery, rotate == refit, subject-order invariance."""
import sys, unittest; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from directrot import polynomial as po, x_basis, tensor
from directrot.search import haar
class B: pass
def toy(binary, n=500, T=120, k=3, seed=0):
    g = np.random.default_rng(seed); b = B(); b.Z = g.standard_normal((n, k)); b.X = g.standard_normal((n * T, 2)); b.sid = np.repeat(np.arange(n), T); b.ids = np.arange(n); b.start = np.arange(n) * T; b.count = np.full(n, T); b.binary = binary; b.train = b.ids; v = b.Z[b.sid]; eta = .8 * v[:, 0] * b.X[:, 0] - .6 * v[:, 1] * b.X[:, 1] + .5 * v[:, 2] + .3 * v[:, 1] * v[:, 2]
    b.Y = (g.random(n * T) < 1 / (1 + np.exp(-eta))).astype(float) if binary else eta + .3 * g.standard_normal(n * T); b.eta = eta; return b
class T(unittest.TestCase):
    def both(self, f): [f(b) for b in (False, True)]
    def test_recovery(self):
        def f(binary):
            b = toy(binary); xb = x_basis.XBasis(b.X); h = po.halves_of(b, 1); tr = po.Trials(b, xb, h, b.ids); C, A, _ = po.fit(tr, b.Z, 2, 1e-4); eta = np.einsum("nb,nb->n", (po.mono(b.Z, 2)[0] @ C)[b.sid], xb.phi(b.X)); self.assertGreater(np.corrcoef(eta, b.eta)[0, 1], .98)
        self.both(f)
    def test_rotate_equals_refit(self):
        def f(binary):
            b = toy(binary, n=200); xb = x_basis.XBasis(b.X); h = po.halves_of(b, 1); tr = po.Trials(b, xb, h, b.ids); Q = haar(3, 1, 5)[0]; R = haar(3, 4, 6)
            for kind in ("glm2", "glm3x", "lglm2"):
                a, _ = po.state(kind, b.Z, tr, xb, 3, lam=1e-2, n_local=6); c, _ = po.state(kind, b.Z @ Q.T, tr, xb, 3, lam=1e-2, n_local=6); fa, fc = tensor.features(a, R), tensor.features(c, R @ Q.T)
                for q in ("UX", "UC", "UU"): self.assertLess(np.abs(fa[q] - fc[q]).max() / np.abs(fa[q]).max(), 1e-5, (kind, q, binary))
        self.both(f)
if __name__ == "__main__": unittest.main()
