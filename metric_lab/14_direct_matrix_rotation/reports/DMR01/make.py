"""Aggregates the seven DMR01 subject-resampling runs (frozen configurations).  python reports/DMR01/make.py"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import pandas as pd; from directrot.io import paths
O, H = paths()[1], Path(__file__).resolve().parent; R = ["keep0", "keep1"] + [f"drop{i}" for i in range(5)]
D = pd.concat([pd.read_csv(O / f"DMR01_{r}/results/blind_recovery.csv").assign(run=r) for r in R]); D.to_csv(H / "blind_recovery_all_runs.csv", index=False)
c = D.pivot_table(index="metric", columns="run", values="passed", aggfunc="sum")[R]; c["all7"] = D.groupby(["metric", "toy"]).passed.min().groupby("metric").sum(); c.to_csv(H / "coverage.csv")
x = D.groupby(["toy", "metric"], sort=False).passed.sum().unstack(1); x.to_csv(H / "passes_per_model.csv"); s = "| 模型（7 次中通过几次） | " + " | ".join(f"`{m}`" for m in x.columns) + " |\n|---|" + "---:|" * x.shape[1] + "\n"
(H / "table.md").write_text(s + "".join(f"| {t} | " + " | ".join(str(int(v)) for v in r) + " |\n" for t, r in zip(x.index, x.to_numpy())), encoding="utf-8"); print(c.to_string()); print(x.to_string())
