"""Tables of the toy-model README: networks and beta, the shared stimulus bank of CR3/CR5, and example trials.
Run from the repository root:  python "docs/04_梳理_until_LAB18/toy_models/build_toy_tables.py"   Needs local outputs/models/generate/."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT, T = Path(__file__).resolve().parents[3], Path(__file__).resolve().parent


def examples(m):
    with np.load(ROOT / f"outputs/models/generate/{m}/s1_generate__dataset.npz") as f: sid, tid, x, h, par, y = (f[k] for k in ("subject_index", "trial_index", "x", "logit", "parameters", "y" if m.endswith("L") else "choice"))
    man = json.loads((ROOT / f"outputs/models/generate/{m}/s1_generate__manifest.json").read_text())
    return [dict(model=m, subject=u, trial=int(tid[t]), T=" ".join(f"{k}={v:.4f}" for k, v in zip(man["parameters"], par[u])), X=" ".join(f"{v:.4f}" for v in x[t]), eta=round(float(h[t]), 4), Y=round(float(y[t]), 4))
            for u in (0, 1) for t in np.flatnonzero(sid[:2000] == u)[:3]]


def main():
    reg = (ROOT / "docs/00_project_flow/06_beta_registry_README.md").read_text(encoding="utf-8").split("\n")
    def table(first):  # first markdown table whose header starts with `first`
        i = next(k for k, l in enumerate(reg) if l.startswith(first)); r = []
        for l in reg[i + 2:]:
            if not l.startswith("|"): break
            r.append([c.strip().strip("*`") for c in l.strip("|").split("|")])
        return r
    a = {r[0]: r for r in table("| 模型 | dim Z")}; b = {r[0]: r for r in table("| 模型 | 起始 β")}; s = {r[0]: r for r in table("| 模型 | S8 对角最小")}
    rows = [dict(model=m, dim_Z=a[m][1], beta=a[m][2], test_R2_by_parameter=a[m][3], test_R2_min=a[m][4], gate=a[m][5], beta_tried_minR2=b[m][4], epochs_total_and_best=b[m][5], prediction=b[m][6], mle_recovery_r=b[m][3],
                 supervised_lowest_matched=s[m][1], supervised_largest_nonmatched=s[m][2], run_folder=b[m][7]) for m in a]
    pd.DataFrame(rows).to_csv(T / "networks_beta_r2.csv", index=False)
    f = np.load(ROOT / "outputs/models/generate/CR3/s1_generate__dataset.npz")["x"]; bank = f[:500]; assert (f.reshape(8000, 500, 6) == bank).all()
    assert (np.load(ROOT / "outputs/models/generate/CR5/s1_generate__dataset.npz")["x"][:500] == bank).all()
    x = pd.DataFrame(bank, columns="gain_A loss_A p_A gain_B loss_B p_B".split()); x.insert(0, "row", range(1, 501)); x.to_csv(T / "stimulus_bank_CR3_CR5.csv", index=False, float_format="%.6g")
    with ProcessPoolExecutor(5) as ex: rows = [r for q in ex.map(examples, a) for r in q]
    pd.DataFrame(rows).to_csv(T / "example_trials.csv", index=False)


if __name__ == "__main__": main()
