import unittest; from base import *
from directrot.moments import mono, wls, derivs, state


class T(unittest.TestCase):
    def test_states_rotate_like_recomputation(self):
        """13.1: rotating cached tensors == recomputing every statistic from rotated data (orders 1-3, all estimators, correlated non-Gaussian Z)"""
        for dist in ("normal", "uniform"):
            bl = fake(lambda z, x: z[:, 0] * x[:, 0] + .5 * z[:, 1] * z[:, 2] + z[:, 1] ** 2 * x[:, 1], corr=True, dist=dist); xb = x_basis.XBasis(bl.X); F, _, _ = subject_features.build(bl, xb, 31); V = bl.Z - bl.Z.mean(0); R = haar1(3, 5)
            for kind in ("mom", "momx", "pol2", "pol3", "pol3x", "loc4", "loc4x"):
                a = tensor.features(state(kind, V, F["ols"], xb, 31)[0], R[None]); b = tensor.features(state(kind, V @ R.T, F["ols"], xb, 31)[0], np.eye(3)[None])
                for q in a: np.testing.assert_allclose(a[q], b[q], rtol=1e-6, atol=1e-8 * np.abs(b[q]).max() + 1e-12, err_msg=f"{kind} {q}")
    def test_symmetric_tensor_contraction_orders_1_to_4(self):
        g = np.random.default_rng(1); V = g.gamma(2, 1, (400, 3)); V = V - V.mean(0); y = g.standard_normal(400); R = haar1(3, 2)
        for r, e in ((1, "na->na"), (2, "na,nb->nab"), (3, "na,nb,nc->nabc"), (4, "na,nb,nc,nd->nabcd")):
            M = np.tensordot(y, np.einsum(e, *[V] * r), 1); N = np.tensordot(y, np.einsum(e, *[V @ R.T] * r), 1)
            for ax in range(r): M = np.moveaxis(np.tensordot(R, M, (1, ax)), 0, ax)
            np.testing.assert_allclose(M, N, rtol=1e-8, atol=1e-8 * np.abs(N).max())
    def test_kernel_eigentensors_reproduce_energy(self):
        g = np.random.default_rng(3); H = g.standard_normal((20, 4, 4, 5)); H = H + H.transpose(0, 2, 1, 3); T, l = tensor.kernel(H); R = haar1(4, 1); e = (tensor.rot2(R[None], T) ** 2 @ l)[0]
        np.testing.assert_allclose(e, (np.einsum("ia,nabq,jb->nijq", R, H, R) ** 2).sum(-1).mean(0), rtol=1e-9)
    def test_derivatives_against_finite_difference(self):
        g = np.random.default_rng(4); V = g.standard_normal((50, 3)); P, A = mono(V, 3); C = g.standard_normal((len(A), 2)); e = 1e-5; D = derivs(V, A, C, 2)
        for i in range(3):
            d = np.zeros(3); d[i] = e; np.testing.assert_allclose(D[:, i], (derivs(V + d, A, C, 1) - derivs(V - d, A, C, 1)) / 2 / e, atol=1e-6)


class Regression(unittest.TestCase):
    def test_prediction_invariant_under_basis_rotation(self):
        g = np.random.default_rng(6); V = g.standard_normal((800, 3)) @ np.array([[1, .5, 0], [0, 1, .2], [0, 0, .7]]); y = np.tanh(V[:, :1]) + .1 * g.standard_normal((800, 1)); R = haar1(3, 9); a, b = (P @ wls(P, y, lam=0) for P in (mono(V, 3)[0], mono(V @ R.T, 3)[0])); np.testing.assert_allclose(a, b, atol=1e-8)


if __name__ == "__main__": unittest.main()
