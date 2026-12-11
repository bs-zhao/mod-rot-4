"""W6-00 synthetic mathematical acceptance.  No model truth is used here."""
import sys, unittest, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sobolrot.pce import multi_indices, design, Rotator, fit_coefficients, predict, basis1d
from sobolrot.features import Structure, xbasis, features
from sobolrot.metrics import Registry
from sobolrot.direct import sobol_direct, pce_sobol


def rot2(t):
    c, s = np.cos(t), np.sin(t); return np.array([[c, -s], [s, c]])


def haar(k, rng):
    Q, R = np.linalg.qr(rng.standard_normal((k, k))); return Q * np.sign(np.diag(R))


def fit_fn(fn, k, D, kind, m=1, n=4000, seed=0):
    rng = np.random.default_rng(seed); A = multi_indices(k, D)
    if kind == "hermite":
        W = rng.standard_normal((n, k)); rho = 1.0
    else:
        W = rng.standard_normal((n, k)); W *= (np.sqrt(k) * rng.uniform(0, 1, n) ** (1 / k) / np.linalg.norm(W, axis=1))[:, None]
        rho = np.sqrt(k)
    C, _ = fit_coefficients(W, fn(W), A, kind, rho=rho, lam=0.0)
    return A, C


class Orthonormal(unittest.TestCase):
    def test_1d(self):
        from numpy.polynomial.hermite_e import hermegauss
        from numpy.polynomial.legendre import leggauss
        x, w = hermegauss(30); w = w / w.sum(); B = basis1d(x, 6, "hermite")
        np.testing.assert_allclose(B.T @ (w[:, None] * B), np.eye(7), atol=1e-10)
        x, w = leggauss(30); w = w / w.sum(); B = basis1d(x, 6, "legendre")
        np.testing.assert_allclose(B.T @ (w[:, None] * B), np.eye(7), atol=1e-10)


class Rotation(unittest.TestCase):
    def test_hermite_exact_and_invariant(self):
        rng = np.random.default_rng(1)
        for k, D in ((2, 4), (3, 3), (4, 4), (6, 3)):
            A = multi_indices(k, D); C = rng.standard_normal((len(A), 5))
            rot = Rotator(k, D, "hermite"); R = haar(k, rng)
            CR = rot.rotate(C, R)
            U = rng.standard_normal((50, k))
            np.testing.assert_allclose(predict(CR, U, A, "hermite"), predict(C, U @ R, A, "hermite"), atol=1e-8)
            deg = A.sum(1)
            for d in range(D + 1):
                e0 = (C[deg == d] ** 2).sum(); e1 = (CR[deg == d] ** 2).sum()
                self.assertLess(abs(e0 - e1), 1e-8 * max(1, e0))
            np.testing.assert_allclose(rot.rotate(CR, R.T), C, atol=1e-8)

    def test_legendre_exact_not_invariant(self):
        rng = np.random.default_rng(2)
        k, D = 3, 3; A = multi_indices(k, D); C = rng.standard_normal((len(A), 4))
        rot = Rotator(k, D, "legendre"); R = haar(k, rng)
        CR = rot.rotate(C, R)
        U = rng.uniform(-1, 1, (40, k))
        np.testing.assert_allclose(predict(CR, U, A, "legendre"), predict(C, U @ R, A, "legendre", rho=np.sqrt(k)), atol=1e-8)


class SobolTruth(unittest.TestCase):
    def test_product_rotation_A3(self):
        # f = u1*u2 under N(0,I): pure interaction 1 at 0 deg; at theta: (u1^2-u2^2) main effects sin^2(2t)
        f = lambda W: (W[:, 0] * W[:, 1])[:, None]
        A, C = fit_fn(f, 2, 2, "hermite")
        rot = Rotator(2, 2, "hermite"); X = np.zeros((1, 1)); S = Structure(A, xbasis(X, False))
        for t in np.linspace(0, np.pi / 2, 7):
            F = features(rot.rotate(C, rot2(t)).reshape(-1, 1, 1), S)
            self.assertAlmostEqual(F["UU2"][0], np.cos(2 * t) ** 2, places=8)
            self.assertAlmostEqual(F["MAIN"].sum(), np.sin(2 * t) ** 2, places=8)
            self.assertAlmostEqual(F["SELF"].sum(), np.sin(2 * t) ** 2, places=8)

    def test_direct_vs_pce(self):
        f = lambda W: np.column_stack([W[:, 0] + 0.5 * W[:, 1] * W[:, 2] + 0.3 * W[:, 2] ** 2, W[:, 1] - W[:, 0] * W[:, 1]])
        A, C = fit_fn(f, 3, 2, "hermite", n=3000)
        p = pce_sobol(C, A); d = sobol_direct(f, 3, n_log2=15, seed=3)
        for S in p["pure"]:
            self.assertLess(abs(p["pure"][S] - d["pure"][S]), 0.03 * p["var"], S)
        self.assertLess(d["closure_rel"], .05)

    def test_mean_mod_closure(self):
        # f = u1*x + u2: E_mean = u2 term, E_mod = u1 term, cond = mean + mod
        rng = np.random.default_rng(4); X = rng.uniform(-1, 1, (64, 1)); X -= X.mean()
        f = lambda W: W[:, [0]] * X.T + W[:, [1]]
        A, C = fit_fn(f, 2, 2, "hermite")
        S = Structure(A, xbasis(X)); F = features(C.reshape(len(A), 1, -1), S)
        self.assertAlmostEqual(F["MMAIN"][1], 1.0, places=8); self.assertAlmostEqual(F["MMAIN"][0], 0.0, places=8)
        self.assertAlmostEqual(F["XMAIN"][0], float(np.mean(X ** 2)), places=8)
        np.testing.assert_allclose(F["MALL"] + F["XALL"], F["FULL"], atol=1e-10)
        self.assertAlmostEqual(F["FULL"].sum(), F["V_lat"], places=10)


class MetricInvariance(unittest.TestCase):
    def test_signed_permutation(self):
        rng = np.random.default_rng(5); k, D = 3, 3
        A = multi_indices(k, D); X = rng.uniform(-1, 1, (16, 2))
        C = rng.standard_normal((len(A), 16)) * np.exp(-A.sum(1))[:, None]
        rot = Rotator(k, D, "hermite"); S = Structure(A, xbasis(X)); reg = Registry()
        bound = reg.bind({}); ids = reg.atomic
        R = haar(k, rng); Pm = np.eye(k)[[2, 0, 1]] * np.array([1, -1, 1])[:, None]
        a = reg.evaluate_all(features(rot.rotate(C, R).reshape(-1, 1, 16), S), bound, ids)
        b = reg.evaluate_all(features(rot.rotate(C, Pm @ R).reshape(-1, 1, 16), S), bound, ids)
        ok = np.isfinite(a) & np.isfinite(b)
        self.assertTrue(np.all(np.isfinite(a) == np.isfinite(b)))
        bad = [ids[i] for i in np.nonzero(ok & (np.abs(a - b) > 1e-8 * np.maximum(1, np.abs(a))))[0]]
        self.assertEqual(bad, [])

    def test_constant_is_undefined(self):
        k, D = 2, 2; A = multi_indices(k, D); C = np.zeros((len(A), 4)); C[0] = 1
        S = Structure(A, xbasis(np.arange(4.)[:, None])); reg = Registry()
        v = reg.evaluate_all(features(C.reshape(-1, 1, 4), S), reg.bind({}), reg.atomic)
        self.assertTrue(np.all(~np.isfinite(v) | (np.abs(v) < np.inf)))
        F = features(C.reshape(-1, 1, 4), S)
        self.assertTrue(np.isnan(reg.f["S.GL.MAIN.S0c0.03"](F)))


if __name__ == "__main__":
    unittest.main()
