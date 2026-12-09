"""A-series: NumPy ports of identifiable modlearn-rot-toy base functions (unit-cube inputs)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import expit, logit

SOURCE_COMMIT = "7c84d4d4202e4ec3d33c625149f2c68e4cbf66ef"
# (parameter names, stimulus dimension)
SPECS = {
    "A1": (("a", "b"), 1),
    "A2": (("a", "b", "c"), 2),
    "A3": (("a", "b"), 2),
    "A5": (("a", "b", "c", "d"), 2),
    "A6": (("a", "b", "c", "d"), 2),
    "A7": (("a", "b"), 1),
    "A8": (("a", "b", "c", "d"), 3),
    "A9": (("b1", "b2", "b3", "b4"), 4),
    "A10": (("a", "b", "c", "d"), 2),
    "A11": (("alpha_u", "lambda_u", "gamma_u", "tau_u"), 6),
}
# Declared departures from the source eta, keyed by full model ID: eta = scale*(source - offset).
# Choice models only (2026-12-04), each after an S2 failure with the source logit:
# A1 range [0,1], r(b)=.49; A2 range [0,3], r=.59/.64/.74; A3 range [0,2], r(b)=.51.
# The L variants keep the source eta; their noise is relative to the logit variance.
LOGIT_AFFINE = {"A1": (8.0, 0.3), "A2": (3.0, 1.0), "A3": (12.0, 0.2), "A6": (3.0, 0.5), "A7": (6.0, 0.5),
                "A8": (4.0, 1.0)}
# Models whose formula takes z = 2x-1 instead of x (saved X stays in (0,1)). A6 pair:
# on [0,1] x1*x2 is 6/7 explained by x1, x2 and S2 failed (r(c)=.29). A7 pair: source
# S2 failed (r(b)=.53) and scaling alone left b weak.
# A9 pair: on [0,1] the b2 and b3 columns correlate .97 and source S2 failed (r(b2)=.45);
# on [-1,1] they are orthogonal.
CENTERED_INPUT = ("A6", "A6L", "A7", "A7L", "A9", "A9L")
# A8 pair (2026-12-04): d enters only through c*d and source S2 failed (r(b)=.32,
# r(d)=.44). Both variants weight the x2 term, centre x3 only (x1, x2 are power bases
# and must stay positive) and keep c away from 0, where d is invisible.
X2_WEIGHT = {"A8": 3.0, "A8L": 3.0}           # eta = a*x1^b + w*c*d*x2^b + c*x3
CENTERED_COLUMNS = {"A8": (2,), "A8L": (2,)}  # only these X columns enter as 2x-1
PARAMETER_LOW = {"A8": {"c": 0.25}, "A8L": {"c": 0.25}}  # T ~ U(low,1); others U(0,1)
# A10 pair (2026-12-04): source S2 failed in both variants (c only through a*c; b near 0
# confounds d with a; choice eta never negative). Only the ranges of T change (2026-12-06:
# widened b to give the NN a 4th usable Z direction; the earlier x2 design was dropped).
PARAMETER_RANGE = {name: {"a": (1., 5.), "b": (.5, 5.5), "c": (0., 2.), "d": (-3.3, -.3)}
                   for name in ("A10", "A10L")}  # sampled AND used as MLE bounds
INPUT_SCALE = {}  # no model rescales x now; saved X is the raw (0,1) design
# A11 pair. 2026-12-06: source S2 failed for tau_u (MLE r .703 < .75; tau in [.5,4] leaves choices
# nearly random), so tau became [1,6]. 2026-12-09: S7 failed for both variants because the logit
# curves are nearly 2-dimensional; alpha, gamma, lambda ranges were widened/narrowed ("R1").
# Only physical ranges change; saved T stay unit coordinates (physical = lo+(hi-lo)*u).
TAU_RANGE = {"A11": (1., 6.), "A11L": (1., 6.)}  # source (.5, 4.)
SOURCE_CPT_RANGES = ((.02, .999), (.3, 5.), (.02, .999))  # alpha, lambda, gamma
CPT_RANGES = {"A11": ((.02, 2.), (.3, 2.), (.02, 3.)), "A11L": ((.02, 2.), (.3, 2.), (.02, 3.))}


def _power(x, b):
    value = np.power(x, b)
    derivative = value * np.log(np.maximum(x, np.finfo(float).tiny))
    return value, derivative


def _cpt_value(g, loss, p, a, lam, gam):
    # Amounts are 200*x dollars, divided by the source's 100 USD scale.
    g, loss = 2*g, 2*loss
    lg = logit(np.clip(p, 1e-12, 1-1e-12))
    ll = logit(np.clip(1-p, 1e-12, 1-1e-12))
    wg, wl = expit(gam*lg), expit(gam*ll)
    pg, dg = _power(g, a)
    pl, dl = _power(loss, a)
    return (wg*pg-lam*wl*pl,
            wg*dg-lam*wl*dl,
            -wl*pl,
            wg*(1-wg)*lg*pg-lam*wl*(1-wl)*ll*pl)


def eta_jac(model, x, theta, x2_weight=1.0, tau_range=(.5, 4.), cpt_ranges=SOURCE_CPT_RANGES):
    """Source eta and analytic d eta/d theta in unit coordinates.

    Leading dimensions broadcast; last dimensions are X and T. The simulator
    samples interior X, where exponent derivatives are well-defined.
    """
    x = np.moveaxis(np.asarray(x, dtype=np.float64), -1, 0)
    t = np.moveaxis(np.asarray(theta, dtype=np.float64), -1, 0)
    a, b = t[:2]
    if model == "A1":
        p, db = _power(x[0], b)
        eta, j = a*p, (p, a*db)
    elif model == "A2":
        eta, j = a*x[0]+b*x[1]+t[2], (x[0], x[1], 1.)
    elif model == "A3":
        eta, j = a*x[0]+a*b*x[1], (x[0]+b*x[1], a*x[1])
    elif model in ("A8", "A10"):
        c, d = t[2:4]
        p, dp = _power(x[0], b)
        q, dq = _power(x[1], b)
        if model == "A10":
            eta = a*p+a*c*q+d
            j = (p+c*q, a*dp+a*c*dq, a*q, 1.)
        else:
            extra = x[2]
            w = x2_weight  # 1 in the source
            eta = a*p+w*c*d*q+c*extra
            j = (p, a*dp+w*c*d*dq, w*d*q+extra, w*c*q)
    elif model == "A5":
        eta = a*x[0]+b*x[0]**2+t[2]*x[1]+t[3]
        j = (x[0], x[0]**2, x[1], 1.)
    elif model == "A6":
        eta = a*x[0]+b*x[1]+t[2]*x[0]*x[1]+t[3]
        j = (x[0], x[1], x[0]*x[1], 1.)
    elif model == "A7":
        e = np.exp(b*x[0])
        eta, j = a*e, (e, a*x[0]*e)
    elif model == "A9":
        f1 = np.sqrt(3)*(x[0]-x[1])
        f2 = 1.5*np.sqrt(5)*(x[0]**2-x[1]**2)
        f3 = np.sqrt(3)*(x[2]-x[3])
        eta, j = a+b*f1+t[2]*f2+t[3]*f3, (1., f1, f2, f3)
    elif model == "A11":
        tau_low, tau_high = tau_range
        (a_low, a_high), (l_low, l_high), (g_low, g_high) = cpt_ranges
        alpha, lam, gam = a_low+(a_high-a_low)*a, l_low+(l_high-l_low)*b, g_low+(g_high-g_low)*t[2]
        tau = tau_low+(tau_high-tau_low)*t[3]
        v = _cpt_value(*x[:3], alpha, lam, gam)
        w = _cpt_value(*x[3:6], alpha, lam, gam)
        z, da, dl, dg = (v[i]-w[i] for i in range(4))
        eta, j = tau*z, ((a_high-a_low)*tau*da, (l_high-l_low)*tau*dl, (g_high-g_low)*tau*dg,
                         (tau_high-tau_low)*z)
    else:
        raise ValueError(f"Unknown A-series model {model}")
    return eta, np.stack(np.broadcast_arrays(*j, eta)[:-1], axis=-1)


class AModelSpec:
    """Implements the existing S1/S2 model contract; no NN special cases."""

    def __init__(self, model_id):
        self.model_id = model_id
        self.base_id = model_id.removesuffix("L")
        self.parameter_names, self.x_dim = SPECS[self.base_id]
        self.n_parameters = len(self.parameter_names)
        self.response = "noisy_logit" if model_id.endswith("L") else "choice"
        self.is_cpt = False  # do not activate legacy CR-specific RNG/design branches
        self.classic = None
        self.bank = None
        self.trial_min = self.trial_max = 500
        self.noise_seed = 10000 + int(self.base_id[1:])
        self.starts = 1 if self.base_id in ("A2", "A5", "A6", "A9") else 8
        self.source_model = "T" + self.base_id[1:]
        self.logit_affine = LOGIT_AFFINE.get(model_id)
        self.centered_input = model_id in CENTERED_INPUT
        self.centered_columns = CENTERED_COLUMNS.get(model_id, ())
        self.x2_weight = X2_WEIGHT.get(model_id, 1.0)
        self.parameter_low = PARAMETER_LOW.get(model_id, {})
        self.parameter_range = PARAMETER_RANGE.get(model_id, {})
        self.input_scale = INPUT_SCALE.get(model_id, 1.0)
        self.tau_range = TAU_RANGE.get(model_id, (.5, 4.))
        self.cpt_ranges = CPT_RANGES.get(model_id, SOURCE_CPT_RANGES)
        # MLE bounds: [0,1] unless a range is declared (PARAMETER_LOW keeps [0,1]).
        bounds = [self.parameter_range.get(name, (0., 1.)) for name in self.parameter_names]
        self.lower, self.upper = (np.array(v, dtype=np.float64) for v in zip(*bounds))

    def prepare(self, design_seed):
        pass

    def sample_parameters(self, count, rng):
        theta = rng.random((count, self.n_parameters))
        for name, low in self.parameter_low.items():
            column = self.parameter_names.index(name)
            theta[:, column] = low+(1-low)*theta[:, column]
        for name, (low, high) in self.parameter_range.items():
            column = self.parameter_names.index(name)
            theta[:, column] = low+(high-low)*theta[:, column]
        return theta

    def sample_inputs(self, count, rng):
        # iid complete rows for every subject/trial; no fixed Sobol grid.
        return np.maximum(rng.random((count, self.x_dim)), np.finfo(float).tiny)

    def logit_jacobian(self, x, theta):
        if self.centered_input:
            x = 2*np.asarray(x, dtype=np.float64)-1
        elif self.centered_columns:
            x = np.array(x, dtype=np.float64)  # copy; the saved design stays raw
            columns = list(self.centered_columns)
            x[..., columns] = 2*x[..., columns]-1
        if self.input_scale != 1:
            x = self.input_scale*np.asarray(x, dtype=np.float64)
        eta, jac = eta_jac(self.base_id, x, theta, self.x2_weight, self.tau_range, self.cpt_ranges)
        if self.logit_affine:
            scale, offset = self.logit_affine
            eta, jac = scale*(eta-offset), scale*jac
        return eta, jac

    def logit(self, x, theta):
        return self.logit_jacobian(x, theta)[0]

    def jacobian(self, x, theta):
        return self.logit_jacobian(x, theta)[1]

    def probabilities(self, eta):
        # A11 has a conservative |eta|<48 bound; avoid float64 rounding to 1.
        # The saved eta and theoretical likelihood remain the original formula.
        return np.clip(expit(eta), np.nextafter(0., 1.), np.nextafter(1., 0.))

    def draw_choice(self, p, rng):
        return rng.binomial(1, p, size=p.shape).astype(np.int8)

    def validate(self, theta, x, trial_counts):
        if (theta.ndim != 2 or theta.shape[1] != self.n_parameters or
                x.ndim != 2 or x.shape[1] != self.x_dim or
                np.any(trial_counts != 500) or not np.all(np.isfinite(theta)) or
                not np.all(np.isfinite(x)) or
                not np.all((theta >= self.lower) & (theta <= self.upper)) or
                not np.all((x > 0) & (x <= 1))):
            raise ValueError(f"{self.model_id}: invalid data, parameter range or trial counts")

    def _initials(self, rng):
        width = self.upper-self.lower
        yield self.lower+width*.5
        for _ in range(self.starts-1):
            yield self.lower+width*rng.uniform(.05, .95, self.n_parameters)

    def fit(self, x, choice, rng):
        y = np.asarray(choice, dtype=float).reshape(-1)
        def objective(t):
            eta, jac = self.logit_jacobian(x, t)
            # Stable Bernoulli negative log-likelihood, including extreme logits.
            loss = np.logaddexp(0., eta)-y*eta
            return loss.sum(), jac.T @ (expit(eta)-y)
        best = None
        for initial in self._initials(rng):
            result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                              bounds=list(zip(self.lower, self.upper)),
                              options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8})
            if result.success and np.isfinite(result.fun) and (best is None or result.fun < best.fun):
                best = result
        if best is None:
            raise RuntimeError(f"{self.model_id}: all bounded Bernoulli MLE starts failed")
        return best.x

    def fit_continuous(self, x, y, rng):
        y = np.asarray(y, dtype=float).reshape(-1)
        best = None
        for initial in self._initials(rng):
            result = least_squares(lambda t: self.logit(x,t)-y, initial,
                                   jac=lambda t: self.jacobian(x,t), bounds=(self.lower,self.upper),
                                   max_nfev=2000)
            if result.success and np.isfinite(result.cost) and (best is None or result.cost < best.cost):
                best = result
        if best is None:
            raise RuntimeError(f"{self.model_id}: all bounded Gaussian MLE starts failed")
        return best.x

    def fisher(self, x, theta, p):
        jac = self.jacobian(x, theta)
        return jac.T @ ((p*(1-p))[:, None]*jac)
