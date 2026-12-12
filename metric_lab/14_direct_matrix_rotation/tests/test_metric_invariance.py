import unittest; from base import *
from directrot.moments import state


def bound(fn, kind="pol3", **kw):
    bl = fake(fn, **kw); xb = x_basis.XBasis(bl.X); F, _, _ = subject_features.build(bl, xb, 31); V = bl.Z - bl.Z.mean(0); S, i = state(kind, V, F["ols"], xb, 31); return metrics.Bound(metrics.registry(), lambda R, need=None: tensor.features(S, R, need), float(S["curv"]), search.haar(bl.k, 200, 4)), bl


class M(unittest.TestCase):
    def test_signed_permutation_invariance_and_finite(self):
        B, _ = bound(lambda z, x: z[:, 0] * x[:, 0] + z[:, 1] * z[:, 2] + z[:, 2] * x[:, 1]); R = search.haar(3, 40, 8); P = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0.]]); a, b = (search.score_all(B, q, B.ids) for q in (R, P @ R)); self.assertTrue(np.isfinite(a).all()); self.assertGreater(len(B.ids), 400)
        bad = [m for m, x, y in zip(B.ids, a, b) if not np.allclose(x, y, rtol=1e-6, atol=1e-8)]; self.assertEqual(bad, [])
    def test_product_at_45_degrees(self):
        """13.2: f = a*b becomes .5(u1^2-u2^2) at 45 deg: minimising interactions prefers the wrong axes, self share the right ones"""
        B, _ = bound(lambda z, x: z[:, 0] * z[:, 1], k=2, n=2000, noise=.05); R = np.array([[[1, 0], [0, 1.]], [[.5 ** .5, -.5 ** .5], [.5 ** .5, .5 ** .5]]]); F = B.F(R); mix, slf = B.eval("UU.mixshare", F), B.eval("UU.selfshare", F); self.assertGreater(mix[0], .95); self.assertLess(mix[1], .05); self.assertLess(slf[0], slf[1])
    def test_scalar_known_values(self):
        q = np.array([[1., 0, 0, 0], [.25] * 4]); np.testing.assert_allclose(metrics.hoy(q), [0, 1], atol=1e-12); np.testing.assert_allclose(metrics.ent(q), [0, 1], atol=1e-9); np.testing.assert_allclose(metrics.tail(q, 1), [0, .75]); np.testing.assert_allclose(metrics.lq(q, .5), [.5, 1])


class Search(unittest.TestCase):
    def test_finds_known_axes_and_orthogonality(self):
        for k, fn in ((2, lambda z, x: z[:, 0] * x[:, 0] + z[:, 1] * x[:, 1]), (4, lambda z, x: z[:, 0] * x[:, 0] + z[:, 1] * x[:, 1] + z[:, 2] * x[:, 2] + z[:, 3])):
            Q = haar1(k, 11); B, bl = bound(lambda z, x: fn(z @ Q.T, x), k=k, p=max(k - 1, 2), n=1500); ids = ["UX.RWGL", "UC.GL.S0.03", "UMX.RWGL", "UX.GL.Q0.1"]; r = search.run(B, k, 31, ids=ids)
            self.assertLess(np.abs(np.einsum("msab,mscb->msac", r["R"], r["R"]) - np.eye(k)).max(), 1e-8); self.assertTrue((np.diff(r["f"], axis=1) >= 0).all())
            self.assertLess(search.d_sp(r["R"][2, 0] @ Q.T), .08); a = search.run(B, k, 31, ids=ids); np.testing.assert_array_equal(a["R"], r["R"])
    def test_flat_objective_reports_zero_spread(self):
        B, _ = bound(lambda z, x: z[:, 0] * x[:, 0], k=2); reg = {"const": (lambda F: np.ones(len(F["UX"])), ("UX",))}; B.reg = reg; B.ids = ["const"]; self.assertEqual(search.run(B, 2, 1)["spread"][0], 0)


if __name__ == "__main__": unittest.main()
