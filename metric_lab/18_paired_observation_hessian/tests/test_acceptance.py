from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from common import freeze, np, unseal
from paired_cache import covariance, draw, materialize, moments


class Acceptance(unittest.TestCase):
    def test_jets_and_cache(self):
        p = torch.tensor([2., 3.], dtype=torch.float64)
        zeros = torch.func.hessian(lambda v: 2 * v[0] + v[1])(p)
        torch.testing.assert_close(zeros, torch.zeros((2, 2), dtype=torch.float64))
        h = torch.func.hessian(lambda v: v[0] * v[1])(p).numpy()
        np.testing.assert_array_equal(h, [[0, 1], [1, 0]])
        q = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2.)
        direct = q @ h @ q.T
        np.testing.assert_allclose(direct, np.diag([-1., 1.]), atol=1e-14)
        # Squaring before rotation erases a relative sign that affects energy.
        hs = np.stack([h, np.diag([1., -1.])])
        a = hs.reshape(2, 4)
        kernel = covariance(a, np.array([.25, .75]))
        R2 = np.kron(q, q)
        control = np.average((q @ hs @ q.T) ** 2, axis=0, weights=[.25, .75])
        np.testing.assert_allclose(np.diag(R2 @ kernel @ R2.T).reshape(2, 2), control)
        np.testing.assert_allclose(np.trace(kernel), control.sum())
        np.testing.assert_allclose(covariance(np.ones((2, 2)), [.25, .75]), np.ones((2, 2)))

    def test_subject_weights_and_provenance(self):
        ids = np.arange(2)
        d = dict(counts=np.array([2, 3]), fixed_bank=False, z=np.array([[1.], [2.]]),
                 x=np.arange(5.)[:, None], starts=np.array([0, 2]), subject_ids=ids, trial_ids=np.array([24,25,19,20,21]))
        p = draw(d, ids, 3, 31)["paired"]
        np.testing.assert_allclose(np.bincount(p.subject, weights=p.weight), [.5, .5])
        np.testing.assert_array_equal(p.trial_id, d["trial_ids"][d["starts"][p.subject] + p.trial])
        with self.assertRaises(ValueError):
            materialize(d, [0], [1], np.array([0]), [1.], True)

    def test_ux_legal_partial_renormalization(self):
        g = np.array([[1., 2.], [3., 4.]])
        h = np.stack([np.eye(2), np.eye(2)])
        ux = np.array([[[1., 2.], [np.nan, np.nan]], [[4., 5.], [3., 4.]]])
        legal = np.array([[True, False], [True, True]])
        b, info = moments(g, h, ux, legal, np.array([.6, .4]))
        np.testing.assert_allclose(info["weights"], [1., .4])
        np.testing.assert_allclose(b["UX"][1], np.outer(ux[1, 1], ux[1, 1]))
        np.testing.assert_allclose(b["UX_COMMON"][0], np.outer(ux[1, 0], ux[1, 0]))

    def test_historical_objectives_and_s0(self):
        from metrics_adapter import check_registry
        from search_poh import batched_refine
        from wave2.optimizers import haar, refine
        check_registry()
        blocks = np.array([1., .4, 2.])
        batch = lambda q: ((q @ np.diag(blocks) @ q.swapaxes(-1, -2)) ** 2).sum(axis=(-2, -1)) - (
            (q ** 2 @ blocks) ** 2).sum(axis=-1)
        q = haar(3, 2, np.random.default_rng(18))
        _, loss = batched_refine(batch, q)
        ref = [refine(lambda r: float(batch(r)), r)["f"] for r in q]
        np.testing.assert_allclose(loss, ref, atol=1e-10)

    def test_lock_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "blind.npz"
            path.write_bytes(b"frozen")
            freeze(root, [path])
            self.assertEqual(len(unseal(root)), 1)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                unseal(root)


if __name__ == "__main__":
    unittest.main()
