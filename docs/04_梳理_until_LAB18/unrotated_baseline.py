"""不旋转、直接用 Z（s9_2，测试被试）时，30 个模型在三档标准下的成绩 -> unrotated_Z_baseline.csv"""
from pathlib import Path
import numpy as np, pandas as pd, quickstart as q
H = Path(__file__).resolve().parent; b = pd.read_csv(H.parent / "03_final_summary/baseline.csv").set_index("toy"); low = {"C1", "C2", "C3", "A2", "A6", "A9"}; rows = []
for m in b.index:
    T, Z, _, _ = q.load(m); C, rough = q.match(q.abs_corr(T, Z)); d = np.diag(C); off = C - np.diag(d); wins = (d > np.maximum(off.max(0), off.max(1))).all()
    rows.append((m, len(C), rough, d.mean() >= .8 and off.max() <= .4 and wins, d.mean() >= b.sup_MCC[m] - .05 and off.max() < (.2 if m.removesuffix("L") in low else .3), d.mean(), d.min(), off.max()))
d = pd.DataFrame(rows, columns="model n_parameters rough higher strict MCC lowest_matched largest_nonmatched".split()); d.round(4).to_csv(H / "unrotated_Z_baseline.csv", index=False, lineterminator="\n"); print(d[["rough", "higher", "strict"]].sum().to_string())
