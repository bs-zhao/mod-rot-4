import sys, unittest; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sobolrot import contrast as ct
rng = np.random.default_rng(0)
def orth(k): return np.linalg.qr(rng.standard_normal((k, k)))[0]
def make(f, k, Xs, h=.7, na=4):
    rowsX, _ = ct.stepped_rows(Xs); anc = rng.standard_normal((na, k)) * .5
    return ct.build(lambda W, j: f(W, rowsX[j]), anc, np.full(na, h), Xs, k, 3)

class T(unittest.TestCase):
    def test_quadratic_tensor(self):                     # contrasts of a quadratic = h^2 R H R^T, total invariant
        k = 3; H = rng.standard_normal((k, k)); H = H + H.T; Xs = rng.standard_normal((20, 2))
        g, err = make(lambda W, X: np.tile((.5 * np.einsum("ni,ij,nj->n", W, H, W))[:, None], (1, len(X))), k, Xs); self.assertLess(err, 1e-18)
        e = ct.ContrastEngine([g], [np.eye(k)])
        for _ in range(3):
            R = orth(k); np.testing.assert_allclose(e._one(g, R)["DD"], (.49 * R @ H @ R.T) ** 2, atol=1e-10)
    def test_bilinear_blocks(self):                      # f = sum_j u_j x_j : DX, DXR diagonal in the true frame, also with correlated X
        k = 3; R0 = orth(k); Z = rng.standard_normal((40, k)); Xs = Z @ np.array([[1, .8, .5], [0, .6, .3], [0, 0, .8]]); Xs = (Xs - Xs.mean(0)) / Xs.std(0)
        g, _ = make(lambda W, X: (W @ R0.T) @ X.T, k, Xs); e = ct.ContrastEngine([g], [orth(k) for _ in range(8)]); F = e._one(g, R0)
        for b in ("DX", "DXR"):
            off = F[b][~np.eye(k, dtype=bool)]; self.assertLess(off.max(), 1e-10 * F[b].max())
    def test_column_order(self):
        k = 2; Xs = rng.standard_normal((30, 3)); Xs[:, 2] += Xs[:, 0]; f = lambda W, X: W[:, :1] * X[:, 0] ** 2 + W[:, 1:] ** 2 * X[:, 1] * X[:, 2]
        p = [2, 0, 1]; st = rng.bit_generator.state; g, _ = make(f, k, Xs); rng.bit_generator.state = st
        q, _ = make(lambda W, X: f(W, X[:, np.argsort(p)]), k, Xs[:, p]); np.testing.assert_allclose(g["KR"][p], q["KR"], atol=1e-8); np.testing.assert_allclose(g["KX"][p], q["KX"], atol=1e-8)
    def test_signed_permutation(self):
        k = 4; Xs = rng.standard_normal((25, 3)); A = rng.standard_normal((k, 3)); g, _ = make(lambda W, X: np.sin(W @ A @ X.T) + W[:, :1] * W[:, 1:2], k, Xs)
        e = ct.ContrastEngine([g], [orth(k) for _ in range(8)]); R = orth(k); S = np.eye(k)[[2, 0, 3, 1]] * np.array([[1], [-1], [-1], [1]])
        for mid, fn in ct.registry().items(): self.assertAlmostEqual(fn(e.F(R)), fn(e.F(S @ R)), places=9, msg=mid)
if __name__ == "__main__": unittest.main()
