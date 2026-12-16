"""Fixed whole-panel comparisons and common resource budgets."""
from .direct.moments import ESTIMATORS


RULES = tuple(
    (est, correction, rule)
    for est in ESTIMATORS
    for correction, rule in (
        ("square", "ajd"), ("square", "interaction"), ("square", "sl0"),
        ("cross", "ajd"), ("cross", "interaction"),
    )
) + tuple((est, "square", rule) for est in ("stein", "gmm", "compact", "riesz")
          for rule in ("lq", "sl0_gradient"))
BUDGETS = {
    "smoke": dict(subjects=128, trials=32, centers=4, degree=2, searches=(8, 8), refine=(1, 1), boot=19),
    "P0": dict(subjects=512, trials=64, centers=16, degree=3, searches=(64, 64), refine=(3, 3), boot=99),
    "P1": dict(subjects=2048, trials=128, centers=32, degree=3, searches=(128, 512), refine=(3, 5), boot=99),
    "C": dict(subjects=0, trials=0, centers=32, degree=3, searches=(400, 2000), refine=(8, 30), boot=99),
}
MEASURES = {
    "raw": "raw_centered_YVV_control",
    "phd": "marginal_Gaussian_pHd_baseline",
    "phd_x": "conditional_Gaussian_and_stimulus_only",
    "stein": "conditional_Gaussian_q_weighted",
    "gmm": "joint_four_component_GMM_q_weighted",
    "compact": "compact_bump_x_empirical_stimulus_marginal_density_floor",
    "riesz": "empirical_q_cubic_probe_projection_ridge_1e-4",
}
