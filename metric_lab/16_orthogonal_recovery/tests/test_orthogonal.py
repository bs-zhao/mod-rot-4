import os
from pathlib import Path
import sys
import unittest

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from orthogonal import Moments, batch_readout, circle_bound, readout, row_bound, witness


class OracleTests(unittest.TestCase):
    def test_known_rotation_and_assignment(self):
        rng = np.random.default_rng(21)
        t = rng.normal(size=(2000, 3))
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        v = (t + rng.normal(scale=.015, size=t.shape)) @ q
        m = Moments.from_data(t, v)
        np.testing.assert_allclose(m.correlation(q), np.corrcoef(t.T, (v @ q.T).T)[:3, 3:], atol=1e-12)
        batch = m.correlation(np.stack((q, np.eye(3))))
        for i, r in enumerate(batch):
            expected = readout(r)[:2]
            self.assertAlmostEqual(batch_readout(batch)[0][i], expected[0], places=12)
            self.assertAlmostEqual(batch_readout(batch)[1][i], expected[1], places=12)
        r, _ = witness(m, np.eye(3), .95, .07)
        mcc, leak, _ = readout(m.correlation(r))
        self.assertGreaterEqual(mcc, .95)
        self.assertLess(leak, .07)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)

    def test_upper_bounds_exclude_repeated_latent_direction(self):
        rng = np.random.default_rng(19)
        v = rng.normal(size=(4000, 2))
        t = np.column_stack((v[:, 0], v[:, 0]))
        m = Moments.from_data(t, v)
        cap, _, _ = row_bound(m.projected, .2)
        circular, _, _ = circle_bound(m, .2)
        self.assertLess(cap, .21)
        self.assertLess(circular, .21)

    def test_jacobian(self):
        rng = np.random.default_rng(20)
        t, v = rng.normal(size=(2, 180, 4))
        m = Moments.from_data(t, v)
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        _, analytic = m.derivative(q)
        plus, minus = q.copy(), q.copy()
        plus[2, 3] += 1e-5
        minus[2, 3] -= 1e-5
        np.testing.assert_allclose((m.correlation(plus) - m.correlation(minus))[:, 2] / 2e-5,
                                   analytic[:, 2, 3], atol=1e-9)

    def test_leakage_gate_is_strict(self):
        c = np.array([[.95, .2], [.01, .94]])
        mcc, leak, _ = readout(c)
        self.assertGreater(mcc, .9)
        self.assertFalse(leak < .2)
