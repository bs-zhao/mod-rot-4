"""New model contracts and legacy panel isolation; no production output writes."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models" / "src"))
sys.path.insert(0, str(ROOT / "nn" / "src"))

from modrot4.a_series import SPECS
from modrot4.model_specs import get_spec
from modrot4.core import generate, save, load, FIELDS, LOGIT_FIELDS
from modrot4.pipeline import ALL_MODELS, A_MODELS, A_LOGIT_MODELS, SUPPORTED_MODELS, dataset_path
from modrot4.cli import parse_args
from modrot4.unified_precheck import run_precheck
from modrot4.noisy_logit_precheck import run_noisy_logit_precheck, fit_subject
from modrot4_nn.specs import get_model, is_logit_model
from modrot4_nn.cli import parse_args as nn_args


class TestASeries(unittest.TestCase):
    def test_registry_and_legacy_panel(self):
        self.assertEqual(len(ALL_MODELS), 12)
        self.assertEqual(tuple(SPECS), A_MODELS)
        self.assertEqual(len(SUPPORTED_MODELS), 32)
        for model in A_MODELS + A_LOGIT_MODELS:
            spec = get_spec(model)
            self.assertEqual(get_model(model).parameter_names, spec.parameter_names)
            self.assertEqual(parse_args("test", ["--model", model]).model, model)
            args = nn_args("test", ["--model", model])
            self.assertEqual(is_logit_model(model), model.endswith("L"))
            self.assertEqual(args.max_epochs, 5000 if model.endswith("L") else 500)
            self.assertEqual(dataset_path(model).parent.name, model)

    def test_paired_data_and_serialization(self):
        for model in A_MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                spec, other = get_spec(model), get_spec(model+"L")
                b = generate(spec, 8, 20261006, 20261023)
                c = generate(other, 8, 20261006, 20261023)
                for field in ("parameters","trial_counts","subject_index","trial_index","x"):
                    np.testing.assert_array_equal(getattr(b,field), getattr(c,field))
                scale, offset = spec.logit_affine or (1., 0.)
                self.assertIsNone(other.logit_affine)
                np.testing.assert_array_equal(b.logit, scale*(c.logit-offset))
                np.testing.assert_allclose(b.p, expit(b.logit), rtol=0, atol=1e-15)
                self.assertEqual(b.x.shape, (4000, spec.x_dim))
                self.assertTrue(np.isin(b.choice, (0,1)).all())
                self.assertTrue(np.all((b.x > 0) & (b.x < 1)))
                self.assertFalse(np.array_equal(b.x[:500],b.x[500:1000]))
                self.assertAlmostEqual(np.std(c.y-c.logit)/(.5*np.std(c.logit)),1.,delta=.06)
                for data, fields in [(b,FIELDS),(c,LOGIT_FIELDS)]:
                    file = Path(tmp)/"data.npz"
                    save(data,file)
                    with np.load(file) as f:
                        self.assertEqual(set(f.files), set(fields))
                    for field in fields:
                        np.testing.assert_array_equal(getattr(load(file),field),getattr(data,field))

    def test_derivatives_and_noiseless_fits(self):
        rng = np.random.default_rng(1)
        for model in A_MODELS:
            with self.subTest(model=model):
                spec = get_spec(model)
                x = spec.sample_inputs(500,rng)
                t = spec.lower+(spec.upper-spec.lower)*rng.uniform(.2,.8,spec.n_parameters)
                eta = spec.logit(x,t)
                jac = spec.jacobian(x,t)
                eps=1e-6
                eye=np.eye(len(t))
                numeric=np.column_stack([(spec.logit(x,t+eps*d)-spec.logit(x,t-eps*d))/(2*eps) for d in eye])
                np.testing.assert_allclose(jac,numeric,rtol=1e-5,atol=1e-7)
                self.assertEqual(np.linalg.matrix_rank(jac),len(t))
                recovered=fit_subject(spec,x,eta,rng)
                np.testing.assert_allclose(spec.logit(x,recovered),eta,atol=1e-5,rtol=0)
                p=spec.probabilities(eta)
                fit=spec.fit(x,rng.binomial(1,p),rng)
                self.assertTrue(np.all((fit>=spec.lower)&(fit<=spec.upper)))

    def test_a8_pair_declared_design(self):
        x = np.array([[.5, .25, .8]])
        t = np.array([.4, .5, .6, .7])
        eta = .4*.5**.5 + 3*.6*.7*.25**.5 + .6*(2*.8-1)
        np.testing.assert_allclose(get_spec("A8L").logit(x, t), eta)
        np.testing.assert_allclose(get_spec("A8").logit(x, t), 4*(eta-1))
        np.testing.assert_array_equal(x, [[.5, .25, .8]])  # saved design is not modified
        for model in ("A8", "A8L"):
            theta = get_spec(model).sample_parameters(4000, np.random.default_rng(2))
            self.assertTrue(.25 <= theta[:, 2].min() < .26)
            self.assertTrue(theta[:, [0, 1, 3]].min() < .01)

    def test_a10_pair_declared_ranges(self):
        x = np.array([[.5, .25]])
        t = np.array([2., 1.5, .4, -3.])
        for model in ("A10", "A10L"):
            spec = get_spec(model)
            np.testing.assert_allclose(spec.logit(x, t), 2.*.5**1.5 + 2.*.4*.25**1.5 - 3.)
            np.testing.assert_array_equal(x, [[.5, .25]])
            theta = spec.sample_parameters(4000, np.random.default_rng(2))
            for column, (low, high) in enumerate(((1, 5), (.5, 5.5), (0, 2), (-3.3, -.3))):
                self.assertTrue(low <= theta[:, column].min() < low+.01*(high-low))
                self.assertTrue(high-.01*(high-low) < theta[:, column].max() <= high)

    def test_a11_pair_declared_ranges(self):
        from modrot4.a_series import _cpt_value
        x = np.array([.6, .2, .7, .3, .4, .5])
        for model in ("A11", "A11L"):
            spec = get_spec(model)
            self.assertEqual(spec.tau_range, (1., 6.))
            for t in (np.array([.3, .4, .5, .0]), np.array([1., 1., 1., 1.]), np.array([.25, .75, .6, .5])):
                alpha, lam, gam, tau = .02+1.98*t[0], .3+1.7*t[1], .02+2.98*t[2], 1.+5.*t[3]
                expected = tau*(_cpt_value(*x[:3], alpha, lam, gam)[0]-_cpt_value(*x[3:], alpha, lam, gam)[0])
                np.testing.assert_allclose(spec.logit(x[None], t), expected)
            theta = spec.sample_parameters(10, np.random.default_rng(0))
            self.assertTrue(np.all((theta > 0) & (theta < 1)))

    def test_removed_models_are_not_supported(self):
        from modrot4_nn.cli import SUPPORTED_MODELS as NN_SUPPORTED
        for model in ("A4", "A4L"):
            self.assertNotIn(model, SUPPORTED_MODELS)
            self.assertNotIn(model, NN_SUPPORTED)
            with self.assertRaises(ValueError):
                get_spec(model)
            with self.assertRaises(ValueError):
                dataset_path(model)
            with self.assertRaises(KeyError):
                get_model(model)


if __name__ == "__main__":
    unittest.main()
