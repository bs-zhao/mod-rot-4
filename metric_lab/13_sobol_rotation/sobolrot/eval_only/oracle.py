"""EVALUATION ONLY.  Never imported by blind stages (enforced by run.py firewall).
Batched true eta (Lab 12 port, itself verified against get_spec(model).logit) and
the true parameter support box in TRAIN-standardised T coordinates."""
import numpy as np
import torch


def support_box(model, T_train):
    """Physical support -> standardised box (lo, hi) with +-inf for unbounded axes."""
    from modrot4.model_specs import get_spec, BOUNDS, BOUNDS3
    spec = get_spec(model)
    if model.startswith("A"):
        lo, hi = np.asarray(spec.lower, float), np.asarray(spec.upper, float)
    elif spec.is_cpt:
        b = BOUNDS[4] if spec.base_id == "CR3" else BOUNDS3; lo, hi = b[:, 0].astype(float), b[:, 1].astype(float)
    else:                                         # C1-C3: Gaussian prior, unbounded support
        lo = np.full(spec.n_parameters, -np.inf); hi = np.full(spec.n_parameters, np.inf)
    if np.any(T_train < lo - 1e-12) or np.any(T_train > hi + 1e-12):
        raise ValueError(f"{model}: TRAIN T outside declared support")
    tm, ts = T_train.mean(0), T_train.std(0)
    return (lo - tm) / ts, (hi - tm) / ts, tm, ts


def batched_oracle(model, pl, tm, ts, T_check, X_check, chunk=20000):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12_functional_structure"))
    from oracle_surface import oracle
    g = oracle(model, pl, tm, ts, T_check, X_check)
    vg = torch.vmap(g)

    def f(Wfull):
        out = []
        with torch.no_grad():
            for i in range(0, len(Wfull), chunk):
                out.append(vg(torch.as_tensor(Wfull[i:i + chunk], dtype=torch.float64)).numpy())
        y = np.concatenate(out)
        if not np.all(np.isfinite(y)): raise FloatingPointError(f"{model}: nonfinite oracle values (support violation?)")
        return y
    return f
