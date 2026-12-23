import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires the isolated CPU PyTorch runtime")
class PullbackTests(unittest.TestCase):
    def test_complete_chain_rule_matches_composite_autograd(self):
        import numpy as np
        import torch
        from pullback import fields, pull

        torch.set_num_threads(1)

        def warp(v):
            return torch.stack((v[0] + 2 * v[0] * v[1], v[1] - v[0] ** 3))

        def oracle(w):
            t, a = w[:2], w[2]
            return torch.sin(t[0]) + .4 * t[1]**2 + t[0] * t[1] + (t[0] - t[1]) * a

        def composite(w):
            return oracle(torch.cat((warp(w[:2]), w[2:])))

        v = np.array([[.7, -.4], [.4, .5]])
        x = np.array([[.2], [-.5], [.7]])
        t = torch.from_numpy(v)
        true_sites = torch.func.vmap(warp)(t).numpy()
        jac = torch.func.vmap(torch.func.jacrev(warp))(t).numpy()
        hmap = torch.func.vmap(torch.func.jacrev(torch.func.jacrev(warp)))(t).numpy()
        via_chain_rule = pull(fields(oracle, true_sites, x), jac, hmap)
        via_composition = fields(composite, v, x)
        for a, b in zip(via_chain_rule, via_composition):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
