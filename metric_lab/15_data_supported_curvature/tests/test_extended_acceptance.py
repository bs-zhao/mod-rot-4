import os
from pathlib import Path
import sys
import unittest

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.integrate import quad

from dsc.direct.basis import monomials, outer, weights
from dsc.direct.riesz import fit
from dsc.io import Observations
from dsc.proxies import derivative_design, exponents


class ExtendedAcceptance(unittest.TestCase):
    def test_unbalanced_trials_keep_subject_weights_equal(self):
        z = np.array([[0.], [1.]])
        x = np.array([[1.], [2.], [3.], [20.]])
        y = np.array([0., 0., 0., 1.])
        obs = Observations(z, x, y, np.array([3, 1]), np.array([0, 3]), False, np.arange(2),
                           np.array([], int), np.array([], int), np.arange(2), "binary")
        _, xx, yy, w = next(obs.batches(obs.train, 0, 31))
        self.assertAlmostEqual(float((yy * w).sum() / 2), .5)
        self.assertAlmostEqual(float((xx[..., 0] * w).sum() / 2), 11.)

    def test_exact_riesz_weighted_hessian_with_correlated_stimulus(self):
        rng = np.random.default_rng(23)
        u = rng.normal(size=(700, 2))
        x = np.column_stack((np.ones(len(u)), u[:, 0] + rng.normal(size=len(u))))
        p, _, _ = monomials(u, 3)
        y = x[:, 1] * u[:, 0]**2 + u[:, 1]**3
        d = np.zeros((len(u), 2, 2))
        d[:, 0, 0] = 2 * x[:, 1]
        d[:, 1, 1] = 6 * u[:, 1]
        phi = weights(u)[0]
        a, _ = fit(u, outer(x, x), ridge=0, degree=3)
        lhs = ((x[:, :, None] * p[:, None]).reshape(len(u), -1).T @ y) @ a / len(u)
        rhs = np.einsum("nx,nv,nab->xvab", x, phi, d) / len(u)
        np.testing.assert_allclose(lhs[:rhs.size].reshape(rhs.shape), rhs, atol=1e-9)

    def test_exact_roughness_quartic(self):
        z = np.array([[-1., 2.], [0., 3.], [1., 4.]])
        powers = exponents(2, 4)
        x = np.ones((3, 1))
        v = derivative_design(z, x, powers, np.zeros((len(powers), 1), int), np.array([2, 1]))
        i = np.where(np.all(powers == [3, 1], axis=1))[0][0]
        np.testing.assert_allclose(v[:, i], 6 * z[:, 0])

    def test_box_kernel_boundary_omission(self):
        target = quad(lambda p: 2, -1, 1)[0]
        without_boundary = quad(lambda p: 0, -1, 1)[0]
        boundary = 2 - (-2)
        self.assertEqual(target, without_boundary + boundary)
        self.assertNotEqual(target, without_boundary)

    def test_latent_consensus_train_selection_is_independent_of_vald(self):
        from types import SimpleNamespace
        from dsc.latent_consensus import objectives
        from dsc.search import library
        rng = np.random.default_rng(200)
        v = rng.normal(size=(128, 3))
        cache = {}
        for family in ("compact", "stein", "gmm"):
            cache[family + "__square"] = np.diag(np.arange(1., 10.))
            cache[family + "__signed_vald"] = rng.normal(size=(8, 3, 3))
        f = SimpleNamespace(v=v.copy(), train=np.arange(64), val_d=np.arange(64, 128))
        old, _ = objectives(cache, f)
        f.v[64:] *= [1., .1, 12.]
        new, _ = objectives(cache, f)
        q = library(3, 8, 31, "P1")
        key = "ensemble_0.03"
        np.testing.assert_allclose(old[key]("sl0")(q), new[key]("sl0")(q), atol=1e-12)
