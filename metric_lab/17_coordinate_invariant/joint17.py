"""Equal-priority latent-distribution and response-structure scores."""
import numpy as np

from behavior17 import legacy_primary
from distribution17 import scores
from score17 import standardized_shapes


METHODS = ("joint_mean", "joint_worst")


def parts(observed, moments, configuration, probe):
    result = {}
    for frame, users in observed.items():
        fm, pm = configuration[frame]
        result[frame] = []
        for label, v in zip(("train", "val_a", "val_d"), users):
            if fm in {"ux_shape", "dimensionless"}:
                b = tuple(moments[f"{frame}|{label}|historical|{key}"] for key in ("G","UU","UX"))
                column = 0 if fm == "ux_shape" else 2
                f = lambda q, b=b, j=column: standardized_shapes(b,q)[:,j]
            else:
                b = tuple(moments[f"{frame}|{label}|{fm}|{key}"] for key in ("G","UU","UX"))
                f = lambda q,b=b: legacy_primary(b,q)
            d = scores(v)[pm]
            raw = np.column_stack((f(probe), d(probe)))
            bottom = raw.min(0)
            denom = np.maximum(np.quantile(raw,.95,axis=0) - bottom, 1e-10)
            def loss(q, f=f, d=d, bottom=bottom, denom=denom):
                return (np.column_stack((f(q),d(q))) - bottom) / denom
            result[frame].append(dict(joint_mean=lambda r,L=loss: np.mean(L(r),axis=1),
                                      joint_worst=lambda r,L=loss: np.max(L(r),axis=1)))
    return result
