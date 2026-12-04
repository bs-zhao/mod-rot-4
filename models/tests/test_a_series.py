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
        self.assertEqual(len(SUPPORTED_MODELS), 34)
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
                for field in ("parameters","trial_counts","subject_index","trial_index","x","logit"):
                    np.testing.assert_array_equal(getattr(b,field), getattr(c,field))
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
                t = rng.uniform(.2,.8,spec.n_parameters)
                eta = spec.logit(x,t)
                jac = spec.jacobian(x,t)
                eps=1e-6
                eye=np.eye(len(t))
                numeric=np.column_stack([(spec.logit(x,t+eps*d)-spec.logit(x,t-eps*d))/(2*eps) for d in eye])
                np.testing.assert_allclose(jac,numeric,rtol=1e-5,atol=1e-7)
                self.assertEqual(np.linalg.matrix_rank(jac),len(t)-(model=="A4"))
                recovered=fit_subject(spec,x,eta,rng)
                np.testing.assert_allclose(spec.logit(x,recovered),eta,atol=1e-5,rtol=0)
                p=spec.probabilities(eta)
                fit=spec.fit(x,rng.binomial(1,p),rng)
                self.assertTrue(np.all((fit>=0)&(fit<=1)))

    def test_negative_control_not_qualified(self):
        for model in ("A4","A4L"):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                spec=get_spec(model)
                data=generate(spec,3,20261006,20261023)
                path=Path(tmp)/"dataset.npz"
                save(data,path)
                report_path=Path(tmp)/"report.json"
                runner=run_noisy_logit_precheck if model.endswith("L") else run_precheck
                module="modrot4.noisy_logit_precheck" if model.endswith("L") else "modrot4.unified_precheck"
                with patch(module+".precheck_path",return_value=report_path):
                    report=runner(spec,data,seed=31,data_path=path)
                self.assertFalse(report["qualified"])
                self.assertFalse(report["checks"]["structural_identifiability"]["passed"])


if __name__ == "__main__":
    unittest.main()
