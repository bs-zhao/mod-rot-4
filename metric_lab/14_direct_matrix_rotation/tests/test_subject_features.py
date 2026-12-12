import unittest; from base import *
from directrot.moments import state


class S(unittest.TestCase):
    def test_x_basis_whitened_and_column_order_free(self):
        g = np.random.default_rng(0); X = g.random((5000, 3)); X[:, 2] = .7 * X[:, 0] + .3 * X[:, 2]; a, b = x_basis.XBasis(X), x_basis.XBasis(X[:, [2, 0, 1]]); P = a.phi(X); np.testing.assert_allclose(P.T @ P / len(P), np.eye(a.b), atol=1e-6)
        c = g.standard_normal((200, 2)); y = X @ c[:3]; ea, eb = (np.einsum("bq,jbc,cq->j", k, o.D, k) for o, k in ((o, np.linalg.lstsq(o.phi(x), y, rcond=None)[0]) for o, x in ((a, X), (b, X[:, [2, 0, 1]])))); np.testing.assert_allclose(ea[[2, 0, 1]], eb, rtol=1e-5)
        j = 1; q = a.panel[:100]; e = 1e-5; d = np.zeros(3); d[j] = e; np.testing.assert_allclose(a._dmono(q, j) @ a.W, (a.phi_std(q + d) - a.phi_std(q - d)) / 2 / e, atol=1e-5)
    def test_recovers_subject_coefficients(self):
        """known b_s for continuous (ols, eb) and binary (eb on the logit scale)"""
        f = lambda z, x: 1.2 * z[:, 0] * x[:, 0] + .8 * z[:, 1]
        for binary in (False, True):
            bl = fake(f, binary=binary, t=300, n=400); xb = x_basis.XBasis(bl.X); F, rel, _ = subject_features.build(bl, xb, 31); P = xb.phi_std(xb.panel[:50]); est = F["eb"][0] @ P.T; ev = np.array([f(np.tile(z, (50, 1)), xb.panel[:50] * xb.s + xb.m) for z in bl.Z]); self.assertGreater(np.corrcoef(est.ravel(), ev.ravel())[0, 1], .95 if binary else .995)
            s = np.polyfit(est.ravel(), ev.ravel(), 1)[0]; self.assertLess(abs(s - 1), .1)
    def test_halves_disjoint(self):
        h = subject_features.halves(np.array([10, 11]), 3); self.assertEqual(h[:10].sum(), 5); self.assertEqual(len(h), 21)
    def test_crossfit_removes_noise_energy(self):
        """13.4: pure noise response -> naive curvature energy positive, cross-fitted total centred on 0 and allowed to be negative"""
        tot = []
        for s in range(12):
            bl = fake(lambda z, x: 0 * z[:, 0], n=300, t=40, noise=1., seed=s); xb = x_basis.XBasis(bl.X); F, _, _ = subject_features.build(bl, xb, s); V = bl.Z - bl.Z.mean(0); tot.append([state(q, V, F["ols"], xb, s)[0]["l2"].sum() for q in ("pol2", "pol2x")])
        t = np.array(tot); self.assertGreater(t[:, 0].min(), 0); self.assertLess(abs(t[:, 1].mean()), .25 * t[:, 0].mean()); self.assertLess(t[:, 1].min(), 0)


if __name__ == "__main__": unittest.main()
