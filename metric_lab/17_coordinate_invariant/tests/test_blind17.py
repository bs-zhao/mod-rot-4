import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common17 import np
from behavior17 import legacy_primary
from distribution17 import scores
from score17 import historical, moment, standardized_shapes


class BlindScoreTests(unittest.TestCase):
    def test_historical_primary_and_dimensionless_scale(self):
        rng = np.random.default_rng(12)
        h = rng.normal(size=(6, 8, 4, 4))
        jet = (rng.normal(size=(6, 8, 4)), (h + h.swapaxes(-1,-2))/2,
               rng.normal(size=(6, 8, 4, 3)))
        q, _ = np.linalg.qr(rng.normal(size=(4, 4, 4)))
        grid = moment(jet)
        metric = "ADAPT.0.1[UX.global.soft.0.03+UU.self.soft.0.01]"
        np.testing.assert_allclose(legacy_primary(grid, q), historical(grid,q,[metric])[:,0], atol=2e-12)
        scaled = moment(tuple(18**order * j for order,j in zip((1,2,1),jet)))
        np.testing.assert_allclose(standardized_shapes(grid,q), standardized_shapes(scaled,q), atol=2e-12)

    def test_marginal_and_copula_signed_permutation_invariance(self):
        rng = np.random.default_rng(13)
        v = rng.uniform(size=(250, 4))**2
        q0, _ = np.linalg.qr(rng.normal(size=(4,4)))
        q1 = np.diag([1.,-1.,-1.,1.]) @ q0[[2,0,3,1]]
        for metric, f in scores(v).items():
            ret = f(np.stack((q0,q1)))
            with self.subTest(metric=metric):
                self.assertAlmostEqual(float(ret[0]), float(ret[1]), places=12)
