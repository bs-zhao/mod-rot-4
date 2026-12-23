import unittest; from base import *
from directrot import latent_distribution as ld
from directrot.incremental import Inc, SUPPORTED
from directrot.moments import state


class I(unittest.TestCase):
    def test_equals_full_features_and_same_search(self):
        for k in (3, 4):
            bl = fake(lambda z, x: z[:, 0] * x[:, 0] + z[:, 1] * z[:, 2] + np.tanh(z[:, 2] * x[:, 1]), k=k, n=500); xb = x_basis.XBasis(bl.X); F, _, _ = subject_features.build(bl, xb, 31); V = bl.Z - bl.Z.mean(0); S, _ = state("pol3rx", V, F["ols"], xb, 31); S.update(ld.state(V, 1)[0]); Q = search.haar(k, 5, 3); need = tuple(sorted(SUPPORTED)); inc = Inc(S, Q, need); ang = np.linspace(-.7, .9, 7); ix = np.array([0, 2, 4])
            for i, j in ((0, 1), (1, 2), (0, k - 1)):
                a = inc.trial(ix, i, j, ang); b = tensor.features(S, search.rot_rows(inc.Q[ix], i, j, np.tile(ang, (3, 1))).reshape(-1, k, k), need)
                for q in need: np.testing.assert_allclose(a[q], b[q], atol=1e-9 * max(1, np.abs(b[q]).max()), err_msg=q)
                inc.commit(ix, i, j, np.array([.3, -.5, .1]))
            f = lambda st: search.run(metrics.Bound(metrics.core_registry(), lambda R, need=None: tensor.features(S, R, need), float(S["curv"]), search.haar(k, 200, 4), st), k, 31, ids=["UX.RWGL+0.3UN.GL.S0.03+3ZI", "FC[UX.RWGL|UU.GL.S0.03]", "JD.UX.eq", "PD.JD"]); a, b = f(S), f(None); np.testing.assert_allclose(a["f"], b["f"], atol=1e-6)


if __name__ == "__main__": unittest.main()
