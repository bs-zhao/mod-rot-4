"""EVALUATION ONLY: pass rate of Haar-random rotations per model (chance level), and expected chance coverage."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from directrot.io import *; from directrot import search; from directrot.eval_only.recovery import Eval
import pandas as pd
out = paths()[1]; rec = []
for t in PANEL:
    ev = Eval(out, t)
    for f in FRAMES: p = np.mean([ev.score(f, R)[0]["passed"] for R in search.haar(ev.Rstar[f].shape[0], 2000, 9)]); rec.append(dict(toy=t, frame=f, chance=p, sup_MCC=ev.sup[f]["MCC"], sup_leak=ev.sup[f]["leak"]))
d = pd.DataFrame(rec); save_csv(LAB / "reports/DM00/chance_level.csv", d); print(d.pivot(index="toy", columns="frame", values="chance").round(3).T.to_string()); print(d.groupby("frame").chance.sum())
