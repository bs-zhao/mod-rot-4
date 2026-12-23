"""Uses only the files in this folder: recomputes U-T correlations (TEST subjects; Lab 16 "train" rows: TRAIN subjects) from Z, T and the saved rotations and compares them with the saved correlations.
python "docs/04_梳理_until_LAB18/verify_extracted.py" """
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; S = {}


def subj(m, part="test"):
    if (m, part) not in S:
        d = pd.read_csv(H / f"toy_models/subjects/{m}.csv.gz"); Z = d.filter(regex=r"^Z\d+$").to_numpy(); s = Z.std(0); t = (d.split == part).to_numpy()
        S[m, part] = {"s9": Z[t], "s9_2": Z[t] / s}, d.filter(regex="^T_").to_numpy()[t]
    return S[m, part]


def corr(m, f, R, part="test"): V, T = subj(m, part); k = len(R); return np.corrcoef(T.T, (V[f] @ R.T).T)[:k, k:]


def check(name, rot, cor, key, r_axis, c_cols, every=1):
    g = dict(tuple(cor.groupby(key))); worst, n = 0, 0
    for i, (k, r) in enumerate(rot.groupby(key)):
        if i % every or k not in g: continue
        q = dict(zip(key, k)); R = r["R"].to_numpy(); K = int(round(len(R) ** .5)); R = R.reshape(K, K); C = g[k]["correlation"].to_numpy().reshape(K, K); n += 1
        D = corr(q.get("toy", q.get("model")), q["frame"], R, "train" if q.get("fitted_on") == "train" else "test"); e = min(np.abs(D - C).max(), np.abs(np.sort(np.abs(D), 1) - np.sort(np.abs(C), 1)).max()); worst = max(worst, e)
    print(f"{name}: {n} rotations, largest difference {worst:.2e}")


if __name__ == "__main__":
    K = "toy frame config run".split()
    for l in ("08", "09", "10", "11", "12", "13", "17"): check("Lab " + l, pd.read_csv(H / f"lab{l}/all_rotations.csv.gz"), pd.read_csv(H / f"lab{l}/all_U_T_correlations.csv.gz"), ["lab"] + K, 0, 0, 7)
    f = lambda n: pd.read_csv(H / f"lab14/final_method_{n}.csv").assign(frame="s9_2")
    check("Lab 14 final method", f("rotations"), f("U_T_correlations"), "model run frame".split(), 0, 0)
    check("Lab 15b", pd.read_csv(H / "lab15b/all_rotations.csv.gz"), pd.read_csv(H / "lab15b/all_U_T_correlations.csv.gz"), "run toy frame config mode".split(), 0, 0, 29)
    check("Lab 16", pd.read_csv(H / "lab16/feasible_rotations.csv"), pd.read_csv(H / "lab16/feasible_U_T_correlations.csv"), "model frame fitted_on".split(), 0, 0)
    check("Lab 18", pd.read_csv(H / "lab18/confirmed_rotations.csv.gz"), pd.read_csv(H / "lab18/confirmed_U_T_correlations.csv.gz"), "seed model frame measure metric stage".split(), 0, 0)
