"""EVALUATION ONLY: Lab 05/11 recovery criterion on TEST subjects, for locked rotations."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..io import load_npz
from ..search import d_sp
THR = lambda toy: .2 if toy.removesuffix("L") in ("C1", "C2", "C3", "A2", "A6", "A9") else .3


def matched(T, U):
    k = T.shape[1]; C = np.corrcoef(T.T, U.T)[:k, k:]; A = np.abs(C); r, c = linear_sum_assignment(-A); m = A[r, c]; O = A.copy(); O[r, c] = -1; return dict(C=C, perm=c, MCC=float(m.mean()), MCC_min=float(m.min()), leak=float(O.max()))


class Eval:
    def __init__(self, out, toy):
        e = load_npz(out / "frozen_inputs/eval_only" / f"{toy}.npz"); self.toy = toy; self.T = e["T"][np.sort(e["test"])]; self.Tall = e["T"]; self.Rstar = {f: e[f + "|R_star"] for f in ("s9", "s9_2")}; m, s = e["Z_mean"], e["Z_std"]
        self.V = {"s9": e["Z_test"] - m, "s9_2": (e["Z_test"] - m) / s}; self.sup = {f: matched(self.T, self.V[f] @ self.Rstar[f].T) for f in self.V}
    def score(self, frame, R):
        q, s = matched(self.T, self.V[frame] @ R.T), self.sup[frame]; gap = s["MCC"] - q["MCC"]
        return dict(MCC=q["MCC"], MCC_min=q["MCC_min"], leak_max=q["leak"], supervised_MCC=s["MCC"], supervised_leak=s["leak"], MCC_gap=gap, dist=d_sp(R @ self.Rstar[frame].T), passed=bool(gap <= .05 and q["leak"] < THR(self.toy)), pass20=bool(gap <= .05 and q["leak"] < .2), pass30=bool(gap <= .05 and q["leak"] < .3), gap02=bool(gap <= .02 and q["leak"] < THR(self.toy))), q["C"]
