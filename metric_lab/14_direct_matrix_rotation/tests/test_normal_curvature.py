"""Second fundamental form: unaffected by bent latent coordinates; diagonal for additive and for gain structures.  Plus ZI and the core registry."""
import unittest; from base import *
from directrot import latent_distribution as ld
from directrot.tensor import normal_part
from directrot.moments import state


class N(unittest.TestCase):
    def test_tensorial_under_curved_coordinates(self):
        """t = w(v): h_v = A'h_tA + g_t . d2w, g_v = A'g_t   ->   normal(h_v) = A' normal(h_t) A, for arbitrary curvature d2w"""
        g = np.random.default_rng(0); n, k, b = 5, 3, 12; gt = g.standard_normal((n, k, b)); ht = g.standard_normal((n, k, k, b)); ht = ht + ht.transpose(0, 2, 1, 3); A = g.standard_normal((n, k, k)); G = 10 * g.standard_normal((n, k, k, k)); G = G + G.transpose(0, 1, 3, 2)
        gv = np.einsum("nai,nab->nib", A, gt); f = lambda h: np.einsum("nai,ncj,nacb->nijb", A, A, h); hv = f(ht) + np.einsum("ncij,ncb->nijb", G, gt); np.testing.assert_allclose(normal_part(gv, hv, 1e-12), f(normal_part(gt, ht, 1e-12)), atol=1e-8)
    def test_diagonal_for_additive_and_gain(self):
        t = np.random.default_rng(1).uniform(-1, 1, (6, 2)); x = np.linspace(-2, 2, 9); f = np.exp(.5 * t[:, 1:] * x); g1, g2 = f, (1.5 + t[:, :1]) * .5 * x * f; h = np.zeros((6, 2, 2, 9)); h[:, 0, 1] = h[:, 1, 0] = .5 * x * f; h[:, 1, 1] = (1.5 + t[:, :1]) * .25 * x * x * f
        q = normal_part(np.stack([g1, g2], 1), h, 1e-12); self.assertLess(np.abs(q[:, 0, 1]).max(), 1e-9); self.assertLess(np.abs(q[:, 0, 0]).max(), 1e-9); self.assertGreater(np.abs(q[:, 1, 1]).max(), 1e-2); self.assertGreater(np.abs(h[:, 0, 1]).max(), .1)
    def test_zi_finds_independent_axes_and_is_flat_for_gaussian(self):
        g = np.random.default_rng(2); Q = haar1(3, 4); R = search.haar(3, 300, 5); out = []
        for Z in (g.uniform(-1, 1, (4000, 3)), g.standard_normal((4000, 3))): S, _ = ld.state(Z @ Q.T, 1); z = lambda r: (lambda F: (F["ZH"] + F["ZS"]).sum(-1))(ld.features(S, r, lambda b: True)); out.append((z(Q.T[None])[0], z(R)))
        (a, A), (b, B) = out; self.assertLess(a, A.min()); self.assertGreater(np.median(A) - a, 10 * B.std())
    def test_reliability_weight(self):
        """rho is high for a reproducible normal curvature and low when the response manifold is flat"""
        out = []
        for fn in (lambda z, x: np.exp(.5 * z[:, 1] * x[:, 0]) * (2 + z[:, 0]) + z[:, 2], lambda z, x: z[:, 0] * x[:, 0] + z[:, 1] * x[:, 1] + z[:, 2]):
            bl = fake(fn, n=800, noise=1.); xb = x_basis.XBasis(bl.X); F, _, _ = subject_features.build(bl, xb, 31); out.append(float(state("pol3a", bl.Z - bl.Z.mean(0), F["ols"], xb, 31)[0]["rho"]))
        self.assertGreater(out[0] - out[1], .4, out)
    def test_core_registry_invariance(self):
        bl = fake(lambda z, x: z[:, 0] * x[:, 0] + z[:, 1] * z[:, 2] + np.tanh(z[:, 2] * x[:, 1]), n=600); xb = x_basis.XBasis(bl.X); F, _, _ = subject_features.build(bl, xb, 31); V = bl.Z - bl.Z.mean(0); S, i = state("pol3rx", V, F["ols"], xb, 31); S.update(ld.state(V, 1)[0]); B = metrics.Bound(metrics.core_registry(), lambda R, need=None: tensor.features(S, R, need), float(S["curv"]), search.haar(3, 200, 4))
        R = search.haar(3, 30, 8); P = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0.]]); a, b = (search.score_all(B, q, B.ids) for q in (R, P @ R)); self.assertEqual(len(B.ids), len(metrics.core_registry())); self.assertEqual([m for m, x, y in zip(B.ids, a, b) if not np.allclose(x, y, rtol=1e-5, atol=1e-7)], [])


if __name__ == "__main__": unittest.main()
