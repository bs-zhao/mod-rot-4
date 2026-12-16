import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import expit

from dsc.direct.basis import CompactBasis, invsqrt, outer, weights
from dsc.direct.moments import energy, whiten
from dsc.direct.riesz import fit
from dsc.direct.scores import Gaussian, Mixture, stein_weights
from dsc.numerics import normal_projection, smooth_hessian, stencil
from dsc.search import Objective, aligned_distance, library, search


class Acceptance(unittest.TestCase):
    def test_weighted_conditional_gaussian_cubic_and_linear(self):
        s, mass = hermegauss(12)
        mass /= mass.sum()
        x, e = np.meshgrid(s, s)
        x, e = x.ravel(), e.ravel()
        mass = outer(mass, mass).ravel()
        v = (2 * x + .4 * e)[:, None]
        score = (-e / .4)[:, None, None]
        second = ((e**2 - 1) / .4**2)[:, None, None, None]
        phi, grad, hess = weights(v)
        wk = stein_weights(phi, grad, hess, score, second)[..., 0, 0]
        for yy, hh in ((1 + v[:, 0] + x, 0 * x), (v[:, 0]**3 + x * v[:, 0]**2, 6 * v[:, 0] + 2 * x)):
            actual = (mass * yy * x) @ wk
            expected = (mass * hh * x) @ phi
            np.testing.assert_allclose(actual, expected, atol=1e-10)
        wrong = np.dot(mass, x * (v[:, 0]**3 + x * v[:, 0]**2) * (v[:, 0]**2 - 4.16) / 4.16**2)
        self.assertGreater(abs(wrong - np.dot(mass, x * (6 * v[:, 0] + 2 * x))), 1.)

    def test_non_gaussian_score_beats_gaussian_for_quartic(self):
        mixture = Mixture(tuple(Gaussian(np.array([m]), np.eye(1), -.5 * np.log(2 * np.pi))
                                for m in (-2., 2.)), np.log([.5, .5]), 1, ())
        u, mass = hermegauss(140)
        mass = np.tile(mass / mass.sum() / 2, 2)
        x = np.r_[u - 2, u + 2][:, None]
        _, _, score2 = mixture.evaluate(x)
        y = x[:, 0]**4
        expected = mass @ (12 * x[:, 0]**2)
        self.assertAlmostEqual(float(mass @ (score2[:, 0, 0] * y)), expected, places=7)
        wrong = mass @ ((x[:, 0]**2 - 5.) / 25 * y)
        self.assertGreater(abs(wrong - expected), 10)

    def test_compact_boundary_and_normalization(self):
        from scipy.integrate import quad
        b = CompactBasis(np.array([[.3]]), np.array([1.7]))
        def scalar(z, order):
            return float(b.derivatives(np.array([[z]]))[order].ravel()[0])
        self.assertAlmostEqual(quad(lambda z: scalar(z, 0), -1.4, 2)[0], 1.)
        self.assertAlmostEqual(quad(lambda z: z**2 * scalar(z, 2), -1.4, 2)[0], 2.)
        self.assertEqual(scalar(2.01, 0), 0.)
        self.assertEqual(scalar(2.01, 1), 0.)
        self.assertEqual(scalar(2.01, 2), 0.)
        self.assertEqual(quad(lambda z: z * z * 0, -1., 1.)[0], 0.)  # Nonvanishing box test loses the boundary term.

    def test_moment_balancing_and_gram_energy(self):
        rng = np.random.default_rng(91)
        v = rng.uniform(-1, 1, size=(600, 2))
        xb = np.column_stack((np.ones(len(v)), v[:, 0] + rng.normal(size=len(v))))
        coeff, d = fit(v, outer(xb, xb), ridge=0, degree=2)
        self.assertLess(d["balance_residual"], 1e-9)
        self.assertTrue(np.isfinite(coeff).all())
        phi = np.column_stack((np.ones(len(v)), v[:, 0], v[:, 0] + v[:, 1]))
        f = v[:, 0] - 2 * v[:, 1]
        transform, rank, _ = invsqrt(phi.T @ phi / len(v))
        self.assertEqual(rank, 3)
        proj = whiten(transform, phi.T @ f / len(v))
        self.assertAlmostEqual(float(proj @ proj), float(np.mean(f * f)), places=12)
        self.assertAlmostEqual(float(energy(np.array([[[1.]]]), np.array([[[-1.]]]))[0, 0]), -1.)

    def test_meshless_quadratic_rotation_and_rank(self):
        rng = np.random.default_rng(51)
        delta = rng.normal(size=(96, 3))
        h = np.array([[2., 1., 0.], [1., 3., 1.], [0., 1., -.9]])
        weight = np.exp(-np.linalg.norm(delta, axis=1))
        y = 4 + delta[:, 1] + .5 * np.sum((delta @ h) * delta, axis=1)
        q = library(3, 8, 31, "P0")[2]
        for d, expect in ((delta, h), (delta @ q.T, q @ h @ q.T)):
            st, diag = stencil(d, weight)
            self.assertLess(diag["residual"], 1e-10)
            np.testing.assert_allclose((y @ st)[3:].reshape(3, 3), expect, atol=1e-10)
        self.assertIsNone(stencil(delta * [1, 0, 1], weight)[0])

    def test_normal_warp_and_smooth_hessian(self):
        grad = np.array([[1., 0.], [0., 1.], [1., 1.]])
        h = np.arange(12.).reshape(3, 2, 2)
        warp = np.einsum("ji,iab->jab", grad, np.arange(8.).reshape(2, 2, 2))
        mass = np.array([.2, .3, .5])
        n, tang, info = normal_projection(grad, h, mass)
        np.testing.assert_allclose(n, normal_projection(grad, h + warp, mass)[0], atol=1e-12)
        self.assertLess(info["residual"], 1e-12)
        self.assertAlmostEqual(float(np.sum(n * tang)), 0., places=10)
        self.assertIsNone(normal_projection(grad * [1, 0], h, mass)[0])
        sample = np.sqrt(2) * np.r_[np.eye(2), -np.eye(2)]
        h0 = np.array([[2., .5], [.5, -1.]])
        np.testing.assert_allclose(smooth_hessian(sample @ h0, sample, np.eye(2)), h0, atol=1e-12)

    def test_binary_chain_and_vanishing_perturbations(self):
        x = .3
        eps = .0001
        f = lambda x: expit(x**2)
        p = f(x)
        analytic = p * (1 - p) * (2 + (1 - 2 * p) * (2 * x)**2)
        self.assertAlmostEqual((f(x + eps) - 2 * p + f(x - eps)) / eps**2, analytic, places=6)
        zeros = np.arange(-3., 4.)
        self.assertLess(np.abs(1 - np.cos(2 * np.pi * zeros)).max(), 1e-12)
        self.assertGreater((2 * np.pi)**2, 0)
        for dt in (.5, .1, .02):
            err = abs(2 * (np.cos(dt) - 1) / dt**2 + 1)
            self.assertLessEqual(err, dt**2 / 12)

    def test_search_interaction_counterexample_and_flat(self):
        h = np.array([[[0., 1.], [1., 0.]]])
        rotations = library(2, 64, 31, "P0")
        diag, q = search(Objective(energy(h), "ajd"), rotations, 3, "P0")
        self.assertEqual(diag["status"], "ok")
        self.assertGreater(aligned_distance(q[diag["best"]], np.eye(2)), .5)
        self.assertEqual(search(Objective(energy(np.eye(2)[None]), "ajd"), rotations, 3, "P0")[0]["status"], "flat")
        self.assertEqual(search(Objective(np.zeros((4, 4)), "ajd"), rotations, 3, "P0")[0]["status"], "undefined")

    def test_firewall_actively_denies_truth_checkpoint_old_rotation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("truth.npz", "checkpoint.pt", "old_rotation.npz", "observations.npz"):
                (root / name).touch()
            code = """from pathlib import Path
from dsc.firewall import guard
import sys
p=Path(sys.argv[1])
guard([p/'observations.npz'], p/'out', [Path(sys.base_prefix)])
(p/'observations.npz').read_bytes()
for filename in ('truth.npz','checkpoint.pt','old_rotation.npz'):
    try:
        (p/filename).read_bytes()
    except PermissionError:
        continue
    raise RuntimeError(filename)
"""
            subprocess.run([sys.executable, "-B", "-c", code, temp], cwd=Path(__file__).resolve().parents[1], check=True)


if __name__ == "__main__":
    unittest.main()
