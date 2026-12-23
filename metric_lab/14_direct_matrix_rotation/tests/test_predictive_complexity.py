import unittest; from base import *
from directrot import predictive_complexity as pc
class P(unittest.TestCase):
    def test_controls_and_recovery(self):
        bl = fake(lambda z, x: z[:, 0] * x[:, 0] + z[:, 1] * x[:, 1] + .5 * z[:, 2] * z[:, 1], n=800); xb = x_basis.XBasis(bl.X); F, _, _ = subject_features.build(bl, xb, 31); Q = haar1(3, 7); S = pc.state(bl.Z @ Q.T, F["ols"][0], xb, 1); R = search.haar(3, 60, 9)
        T = np.matmul(S["EI"], pc.hermite(np.matmul(S["EP"], np.swapaxes(R, 1, 2)), S["EA"])); np.testing.assert_allclose(np.matmul(T, np.swapaxes(T, 1, 2)), np.tile(np.eye(T.shape[-1]), (60, 1, 1)), atol=1e-8)   # orthogonal action: l2 penalty and plain NLL cannot see R
        v = pc.features(S, R, lambda b: b == "Eel0.03")["Eel0.03"]; a = pc.features(S, Q.T[None], lambda b: b == "Eel0.03")["Eel0.03"][0]; self.assertLess(a, v.min())
        G = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0.]]); np.testing.assert_allclose(pc.features(S, G @ R[:5], lambda b: True)["Egr0.01"], pc.features(S, R[:5], lambda b: True)["Egr0.01"], rtol=1e-6)
if __name__ == "__main__": unittest.main()
