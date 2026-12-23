"""Evaluation only: puts the blind rotations of Labs 08-14, 17 and 18-P on one scale (TEST subjects, three standards).
Run from the repository root; needs local outputs/.  python "docs/04_梳理_until_LAB18/rescore_blind_labs.py" <lab14 worktree> <Lab 17 output folder>
rough : every matched |r| > .55 and larger than the other |r| of its row and column
higher: MCC >= .80, largest non-matched |r| <= .40, matched larger than the rest of its row and column
strict: MCC >= supervised MCC - .05 and largest non-matched |r| < .2 (C1 C2 C3 A2 A6 A9 + L) or < .3 (others)
Writes scoreboard_by_model.csv (chosen configurations), labXX/all_configs_three_standards.csv (every configuration),
labXX/all_results_by_model.csv.gz, all_U_T_correlations.csv.gz, all_rotations.csv.gz (every single result)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT, HERE = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent
W, L17 = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(W / "metric_lab/14_direct_matrix_rotation"))
from directrot.eval_only.recovery import Eval, matched, THR
BASE = "C1 C2 C3 CR3 CR4 CR5 A1 A2 A3 A6 A7 A8 A9 A10 A11".split(); PANEL = BASE + [t + "L" for t in BASE]
TWO = "A1 A3 A7 A1L A3L A7L".split()
E = {t: Eval(W / "outputs/metric_lab/14_direct_matrix_rotation", t) for t in PANEL}
ML, OUT = ROOT / "metric_lab", ROOT / "outputs/metric_lab"
rows, mats = [], {}


def add(lab, toy, frame, config, run, C, R=None):
    C = np.asarray(C, float); A = np.abs(C); k = len(A)  # rows: parameters, columns: U axes
    from scipy.optimize import linear_sum_assignment as lsa
    r, c = lsa(-A); M = A[:, c]; d = np.diag(M); X = M - 2 * np.eye(k); mats.setdefault((lab, toy, frame, config, str(run)), (C[:, c], None if R is None else np.asarray(R)[c]))
    mcc, leak, mg = d.mean(), X.max(), (d - np.maximum(X.max(0), X.max(1))).min()
    rows.append((lab, toy, frame, config, run, mcc, d.min(), leak, mg, d.min() > .55 and mg > 0,
                 mcc >= .8 and leak <= .4 and mg > 0, mcc >= E[toy].sup[frame]["MCC"] - .05 and leak < THR(toy)))


corr = lambda t, f, R: matched(E[t].T, E[t].V[f] @ R.T)["C"]
z = np.load(ML / "08_wave4_2_second_wave/results/recovery_correlations.npz"); g = np.load(ML / "08_wave4_2_second_wave/results/found_rotations.npz")
for k in z.files:
    p = k.split("|")
    if len(p) == 9 and p[0] in ("BS-A", "BS-B", "BS-C") and p[1] in E and p[2] == "E02" and p[4] == "Q01" and (p[5] == ("MASK-ALL" if p[1][:3] in ("CR3", "CR5") else "FULL")):
        add("Lab 08", p[1], p[3], "E02", p[6] + p[7], z[k], g[k])
z = np.load(ML / "09_wave4_2_third_wave/results/finalist_found_rotations.npz")
for k in z.files:
    p = k.split("|")
    if p[0] == "FIN" and p[1] in E: add("Lab 09", p[1], p[3], p[2], p[6] + p[7], corr(p[1], p[3], z[k]), z[k])
z = np.load(ML / "10_wave4_2_fourth_wave/results/rep_recovery_correlations.npz"); g = np.load(ML / "10_wave4_2_fourth_wave/results/rep_found_rotations.npz")
for k in z.files:
    p = k.split("|")
    if p[0] == "REP-1" and p[1] in E: add("Lab 10", p[1], p[3], p[2] + "@Q05", p[6] + p[7], z[k], g[k])
for f in sorted((OUT / "11_a_series_w4/A18r1/blind/CONF-A").glob("*/*.npz")):
    z = np.load(f); t = f.parent.name
    for k in z.files:
        p = k.split("|")
        if p[-1] == "R" and "@C" in p[1]: add("Lab 11", t, p[0], f.stem.replace("__", "@"), p[3] + p[4], corr(t, p[0], z[k]), z[k])
for run in ("W5pilot", "W5col"):
    z = np.load(OUT / f"12_functional_structure/{run}/results/recovery_correlations.npz")
    g = np.load(OUT / f"12_functional_structure/{run}/results/found_rotations.npz")
    for k in z.files: p = k.split("|", 4); add("Lab 12 " + run, p[0], p[1], p[4], p[2], z[k], g[k] if k in g.files else None)
for run in ("W6A", "W6B"):
    z = np.load(ML / f"13_sobol_rotation/results/{run}/recovery_correlations.npz"); g = np.load(OUT / f"13_sobol_rotation/{run}/results/found_rotations.npz")
    for k in z.files: p = k.split("|", 3); add("Lab 13 " + run, p[0], p[2], p[1] + "|" + p[3], "31", z[k], g[k])
for run in ("W6C", "W6D", "W6D_ref"):
    for s in (31, 73, 101):
        g = ML / f"13_sobol_rotation/results/{run}/corr_i{s}_s{s}.npz"
        if g.exists():
            z = np.load(g); R = {}
            for b in (OUT / f"13_sobol_rotation/{run}/blind").glob(f"*/i{s}_s{s}.npz"):  # one search file per model; "rows" says which rotation is which configuration
                with np.load(b) as y: R |= {f"{b.parent.name}|{q['measure']}|{q['variant']}|{q['metric']}": y[q["tag"]] for q in json.loads(str(y["rows"])) if q["tag"] in y.files}
            for k in z.files: p = k.split("|", 3); add("Lab 13 " + run, p[0], p[2], p[1] + "|" + p[3], str(s), z[k], R[k])
for trk, first in (("B", "CI_B_E"), ("C", "CI_C"), ("D", "CI_D")):
    for s, run in ((31, first), (73, f"CI_G_{trk}_73"), (101, f"CI_G_{trk}_101")):
        for q in sorted((L17 / run / "jobs").iterdir()):
            z = np.load(q / "rotations.npz")
            for k in z.files:
                fr, c, mode = k.split("|")
                if mode == "DEP": add("Lab 17", q.name, fr, c, str(s), corr(q.name, fr, z[k]), z[k])
D = pd.DataFrame(rows, columns="lab toy frame config run MCC MCC_min leak margin rough higher strict".split())
x = pd.read_csv(ROOT / "docs/03_final_summary/practical_all_runs.csv").rename(columns=dict(practical="higher", metric="config"))
x["lab"], x["frame"] = "Lab 14", "s9_2"; D = pd.concat([D, x[D.columns]])
x = pd.read_csv(ML / "18_paired_observation_hessian/reports/POH02/per_model_confirmation.csv")
x = x[x.stage == "val_d"].rename(columns=dict(model="toy", seed="run", leak_max="leak", margin_min="margin", practical="higher"))
x["config"], x["lab"] = x.measure + "|" + x.metric, "Lab 18-P"; x["rough"] = (x.MCC_min > .55) & (x.margin > 0); D = pd.concat([D, x[D.columns]])
for c in ("rough", "higher", "strict"): D[c] = D[c].astype(bool)
D["run"] = D.run.astype(str); K = ["lab", "toy", "frame", "config", "run"]
q = D[D.duplicated(K, keep=False)].groupby(K); print("seeds repeated in several batches:", q.ngroups, "max MCC difference", (q.MCC.max() - q.MCC.min()).max(), "same strict result:", (q.strict.nunique() == 1).all())
D = D.drop_duplicates(K).reset_index(drop=True)
nm = {r.model: [q.split("=")[0].strip() for q in r.test_R2_by_parameter.split(",")] for r in pd.read_csv(HERE / "toy_models/networks_beta_r2.csv").itertuples()}; gz = dict(method="gzip", mtime=0)
for n, q in D[~D.lab.isin(["Lab 14", "Lab 18-P"])].groupby(D.lab.str[4:6]):  # every number of every blind result, one row per model x configuration x run
    o = HERE / f"lab{n}"; o.mkdir(exist_ok=True); q.to_csv(o / "all_results_by_model.csv.gz", index=False, float_format="%.5g", compression=gz)
    v = [(l, t, f, c, r, nm[t][i], nm[t][j], C[i, j]) for (l, t, f, c, r), (C, _) in mats.items() if l[4:6] == n for i in range(len(C)) for j in range(len(C))]
    pd.DataFrame(v, columns="lab toy frame config run parameter U_axis_matched_to correlation".split()).to_csv(o / "all_U_T_correlations.csv.gz", index=False, float_format="%.4f", compression=gz)
    v = [(l, t, f, c, r, nm[t][i], j + 1, R[i, j]) for (l, t, f, c, r), (_, R) in mats.items() if l[4:6] == n and R is not None for i in range(len(R)) for j in range(len(R))]
    if v: pd.DataFrame(v, columns="lab toy frame config run U_axis_matched_to Z_axis R".split()).to_csv(o / "all_rotations.csv.gz", index=False, float_format="%.6f", compression=gz)
    print("lab", n, len(q), "results", len(v), "rotation cells")
S = []
for (l, f, c), g in D.groupby(["lab", "frame", "config"]):
    r = dict(lab=l, frame=f, config=c, models=g.toy.nunique(), runs=g.run.nunique())
    for s in ("rough", "higher", "strict"):
        n = g.groupby("run")[s].sum(); a = g.groupby("toy")[s].all()
        r |= {s + "_min": int(n.min()), s + "_max": int(n.max()), s + "_all_runs": int(a.sum()), s + "_all_runs_3plus_params": int(a[~a.index.isin(TWO)].sum())}
    S.append(r)
S = pd.DataFrame(S)
for n, q in S.groupby(S.lab.str[4:6]):
    if n in ("14", "18"): continue  # those labs have their own per-run tables
    (HERE / f"lab{n}").mkdir(exist_ok=True)
    q.sort_values(["rough_all_runs", "higher_all_runs", "strict_all_runs"], ascending=False).to_csv(HERE / f"lab{n}/all_configs_three_standards.csv", index=False)
P = [("Lab 08", "s9_2", "E02"), ("Lab 09", "s9", "RW-GL-l0.75-a1.0"), ("Lab 10", "s9", "RW-GL-l0.75-a1.0@Q05"), ("Lab 11", "s9", "RW-GL-l0.75-a1.0@Q05"),
     ("Lab 12 W5pilot", "s9", "CTRL.RWGL"), ("Lab 13 W6C", "s9", "h05|T.DX.RWGL+curv*mixed"), ("Lab 14", "s9_2", "FC[UX.RWGL|UU.GL.S0.03]"),
     ("Lab 17", "s9_2", "fisher_metric"), ("Lab 18-P", "s9", "paired|FC[UX.RWGL|UU.GL.S0.03]")]
key = pd.DataFrame(P, columns=["lab", "frame", "config"]); d = D.merge(key)
g = d.groupby(["lab", "toy"], sort=False).agg(frame=("frame", "first"), config=("config", "first"), runs=("run", "nunique"), MCC=("MCC", "median"), lowest_matched=("MCC_min", "median"),
    largest_nonmatched=("leak", "median"), rough_runs=("rough", "sum"), higher_runs=("higher", "sum"), strict_runs=("strict", "sum")).round(4).reset_index()
g.to_csv(HERE / "scoreboard_by_model.csv", index=False)
pd.set_option("display.width", 250); print(S.merge(key).to_string())
nz = ~S.config.str.contains("ZI|kurt|cumul|latent|sum|joint", case=False)
for l, q in S[nz & S.models.ge(25)].groupby("lab"):
    print("\n", l, len(q), "configs; median rough", q.rough_max.median(), "higher", q.higher_max.median(), "strict", q.strict_max.median())
    print(pd.concat([q.nlargest(2, ["rough_all_runs", "higher_all_runs"]), q.nlargest(2, ["higher_all_runs", "rough_all_runs"]), q.nlargest(2, ["strict_all_runs", "rough_all_runs"])]).iloc[:, 1:].to_string())
print(S[S.lab.isin(["Lab 09", "Lab 10", "Lab 11", "Lab 08"])].to_string())
