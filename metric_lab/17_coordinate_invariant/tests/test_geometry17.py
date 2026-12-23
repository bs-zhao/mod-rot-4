import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from geometry17 import affine_conditions, jets, polar, pull
from score17 import corrected, historical, moment
from common17 import historical_metrics
from structure_metrics import Features, REG
from registry import Registry


class GeometryChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.a = np.array([[1.3, .4, .1], [-.2, .8, .7], [.05, .2, 1.4]])
        h = rng.normal(size=(7, 9, 3, 3))
        self.f = (rng.normal(size=(7, 9, 3)), (h + h.swapaxes(-1, -2))/2,
                  rng.normal(size=(7, 9, 3, 2)))
        self.rot = np.stack((np.eye(3), np.linalg.qr(rng.normal(size=(3, 3)))[0]))

    def test_exact_metric_recovers_scores_and_native_registry(self):
        ids = historical_metrics()
        q, _ = polar(self.a)
        original = moment(self.f)
        got = historical(corrected(moment(pull(self.f, self.a)), self.a.T @ self.a), self.rot @ q, ids)
        np.testing.assert_allclose(got, historical(original, self.rot, ids), rtol=1e-10, atol=1e-10)
        g, h, ux = original
        registry = Registry(dict(G=g[None], UU=h[None], UU_IN=h[None], UX=ux))
        native = np.array([[registry.objective(name)(r) for name in ids] for r in self.rot])
        np.testing.assert_allclose(native, historical(original, self.rot, ids), rtol=1e-12, atol=1e-12)

    def test_path_and_jet_decomposition(self):
        q, b, mats = affine_conditions(self.a, [0., .5, 1.])
        np.testing.assert_allclose(mats["path_0.00"], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(mats["path_1.00"], b, atol=1e-12)
        np.testing.assert_allclose(b @ q, self.a, atol=1e-12)
        rng = np.random.default_rng(20)
        j = rng.normal(size=(7, 3, 3))
        h = rng.normal(size=(7, 3, 3, 3))
        d = jets(q, b, j, h)
        a, ah = d["axial_nonlinear"]
        c, ch = d["cross_nonlinear"]
        f, fh = d["cubic_full"]
        np.testing.assert_allclose(a + c - b, f, atol=1e-12)
        np.testing.assert_allclose(ah + ch, fh, atol=1e-12)
