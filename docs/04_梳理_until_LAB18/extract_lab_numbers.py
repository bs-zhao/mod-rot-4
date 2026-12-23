"""Numbers extracted from the large local outputs of Labs 01, 10, 12, 14 (final method), 15b, 16 and 18 (caches, checkpoints and curves stay local).
python "docs/04_梳理_until_LAB18/extract_lab_numbers.py" <folder with the lab15-, lab16-, lab18- worktrees> [section ...]"""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment as lsa
H = Path(__file__).resolve().parent; ROOT = H.parents[1]; O = ROOT / "outputs/metric_lab"; C = Path(sys.argv[1]); gz = dict(method="gzip", mtime=0)
wt = lambda n, d: C / n / "mod-rot-4/outputs/metric_lab" / d
par = {r.model: [q.split("=")[0].strip() for q in r.test_R2_by_parameter.split(",")] for r in pd.read_csv(H / "toy_models/networks_beta_r2.csv").itertuples()}


def save(f, d, fmt="%.5g"): (H / f).parent.mkdir(exist_ok=True); d.to_csv(H / f, index=False, float_format=fmt, **(dict(compression=gz) if f.endswith("gz") else {})); return f"{f} {d.shape}"


def cells(key, M, rows, cols, name): return [key + (rows[i], cols[j], M[i, j]) for i in range(len(M)) for j in range(M.shape[1])]


def lab01():
    x = []
    for f in sorted((O / "01_hessian_curvature_energy").glob("*/*/*/*/diagnostics/*/correlations.csv")):
        q = f.relative_to(O / "01_hessian_curvature_energy").parts; x.append(pd.read_csv(f).assign(model=q[0], network=q[1], experiment=q[3], frame=q[5]))
    return save("lab01/analytic_vs_inferred_correlations.csv.gz", pd.concat(x))


def lab10():
    x = []; d = O / "10_wave4_2_fourth_wave/W4r1/confirmation"
    for f in sorted((d / "eval_only").glob("*.npz")):
        m, s = f.stem.split("@"); e = np.load(f, allow_pickle=True); T = e["T"]
        with np.load(d / "payload" / f.name, allow_pickle=True) as z: Z, tr, va = z["z"], z["split_train"], z["split_validation"]
        p = np.full(len(T), "test", object); p[tr] = "train"; p[va] = "validation"; assert (np.flatnonzero(p == "test") == np.sort(e["test"])).all()
        q = pd.DataFrame(dict(model=m, train_seed=int(s.split("T")[1]), subject=np.arange(len(T)), split=p))
        for i in range(6): q[f"T{i+1}"] = T[:, i] if i < T.shape[1] else np.nan
        for i in range(6): q[f"Z{i+1}"] = Z[:, i] if i < Z.shape[1] else np.nan
        x.append(q)
    a, b, S = [], [], {}
    for f in sorted((O / "10_wave4_2_fourth_wave/W4r1/blind").glob("CONF-A*/*/*.npz")):  # blind rotations found on the new networks
        m, s = f.parent.name.split("@"); s = int(s.split("T")[1]); batch = f.parent.parent.name
        if (m, s) not in S:
            q = next(d for d in x if d.model.iloc[0] == m and d.train_seed.iloc[0] == s); t = (q.split == "test").to_numpy(); Z = q.filter(regex=r"^Z\d").dropna(axis=1).to_numpy(float)
            S[m, s] = q.filter(regex=r"^T\d").dropna(axis=1).to_numpy(float)[t], {"s9": Z[t], "s9_2": Z[t] / Z.std(0)}
        T, V = S[m, s]; z = np.load(f)
        for k in z.files:
            if not k.endswith("|R"): continue
            p = k.split("|"); R = z[k]; n = len(R); M = np.corrcoef(T.T, (V[p[0]] @ R.T).T)[:n, n:]; i, j = lsa(-np.abs(M)); key = (batch, m, s, p[0], f.stem.replace("_at_", "@").replace("__", "@"), "|".join(p[1:-1]))
            a += cells(key, R[j], par[m], range(1, 9), ""); b += cells(key, M[:, j], par[m], par[m], "")
    k = "batch model train_seed frame config run".split()
    return [save("lab10/new_networks_T_and_Z_by_subject.csv.gz", pd.concat(x), "%.4g"), save("lab10/new_networks_rotations.csv.gz", pd.DataFrame(a, columns=k + "U_axis_matched_to Z_axis R".split()), "%.6f"),
            save("lab10/new_networks_U_T_correlations.csv.gz", pd.DataFrame(b, columns=k + "parameter U_axis_matched_to correlation".split()), "%.4f")]


def lab12():
    r = []
    for run in ("W5pilot", "W5col", "W5robust"):
        x = [pd.read_csv(f) for f in sorted((O / f"12_functional_structure/{run}/screen").glob("*/s9*_i31.csv"))]
        r.append(save(f"lab12/local_sweep_by_model_{run}.csv.gz", pd.concat(x).drop(columns=["seed"]), "%.3g"))
    return r


def lab13(): return save("lab13/W6A_local_sweep_by_model.csv.gz", pd.concat([pd.read_csv(f) for f in sorted((O / "13_sobol_rotation/W6A/screen").glob("*/i31.csv"))]), "%.3g")


def lab14():
    sys.path.insert(0, str(H)); from verify_extracted import subj
    z = np.load(ROOT / "docs/03_final_summary/final_rotations.npz"); a, b = [], []
    for k in z.files:
        m, run = k.split("|")
        if run in ("center", "scale"): continue
        R = z[k]; V, T = subj(m); n = len(R); M = np.corrcoef(T.T, (V["s9_2"] @ R.T).T)[:n, n:]; i, j = lsa(-np.abs(M)); a += cells((m, run), R[j], par[m], range(1, 9), ""); b += cells((m, run), M[:, j], par[m], par[m], "")
    return [save("lab14/final_method_rotations.csv", pd.DataFrame(a, columns="model run U_axis_matched_to Z_axis R".split()), "%.6f"), save("lab14/final_method_U_T_correlations.csv", pd.DataFrame(b, columns="model run parameter U_axis_matched_to correlation".split()), "%.4f")]


def lab15b():
    D = wt("lab15-data-supported-curvature", "15_data_supported_curvature"); a, b, r = [], [], []
    for f in sorted(glob.glob(str(D / "*/eval/**/*_UT.npz"), recursive=True)):
        run = Path(f).relative_to(D).parts[0]; n = os.path.basename(f)[:-7]; toy = n.split("_")[0]; fr = "s9_2" if "_s9_2" in n else "s9"
        if run not in "DSCA01 DSCA02 DSCA03 DSCC01 DSCC02 DSCD01 DSCE01 DSCF01 DSCF02 DSC_REF00".split(): continue
        z = np.load(f); g = D / run / "jobs" / n[:-3] if n.endswith("_UT") else D / run / "jobs" / n; g = g / "rotations_and_moments.npz"; J = np.load(g, allow_pickle=True) if g.exists() else {}
        for k in z.files:
            if not k.endswith("__signed_UT"): continue
            c, mode = k[:-11].rsplit("__", 1); key = (run, toy, fr, c, mode); M = z[k]
            if not np.isfinite(M).all(): a.append(key + (np.nan,) * 4 + (False, False)); continue
            i, j = lsa(-np.abs(M)); M = M[:, j]; A = np.abs(M); d = np.diag(A); X = A - 2 * np.eye(len(A))
            if k[:-11] in J: r += cells(key, J[k[:-11]][j], par[toy], range(1, 9), "")
            mg = (d - np.maximum(X.max(0), X.max(1))).min()
            a.append(key + (d.mean(), d.min(), X.max(), mg, d.min() > .55 and mg > 0, d.mean() >= .8 and X.max() <= .4 and mg > 0)); b += cells(key, M, par[toy], par[toy], "")
    k = "run toy frame config mode".split()
    print("lab15b rotations", len(r), "of", len(b))
    return [save("lab15b/all_rotations.csv.gz", pd.DataFrame(r, columns=k + "U_axis_matched_to Z_axis R".split()), "%.5f"), save("lab15b/all_results_by_model.csv.gz", pd.DataFrame(a, columns=k + "MCC MCC_min leak margin rough higher".split())), save("lab15b/all_U_T_correlations.csv.gz", pd.DataFrame(b, columns=k + "parameter U_axis_matched_to correlation".split()), "%.4f")]


def lab16():
    D = wt("lab16-orthogonal-recovery", "16_orthogonal_recovery") / "ORTHO01"; a, b = [], []
    for s in ("train", "test"):
        for f in sorted((D / s).glob("*.npz")):
            z = np.load(f)
            for fr in ("s9", "s9_2"):
                if fr + "_R" in z.files: a += cells((f.stem, fr, s), z[fr + "_R"], range(1, 9), range(1, 9), "")
                if fr + "_corr" in z.files: b += cells((f.stem, fr, s), z[fr + "_corr"], par[f.stem], range(1, 9), "")
    k = "model frame fitted_on".split()
    return [save("lab16/feasible_rotations.csv", pd.DataFrame(a, columns=k + "U_axis Z_axis R".split()), "%.6f"), save("lab16/feasible_U_T_correlations.csv", pd.DataFrame(b, columns=k + "parameter U_axis correlation".split()), "%.4f")]


def lab18():
    D = wt("lab18-paired-observation-hessian", "18_paired_observation_hessian"); r = [save("lab18/first_round_all_results_by_model.csv.gz", pd.read_csv(D / "POH01R/results/per_model_recovery.csv"))]
    for f, n, col, end in (("confirmed_UT_all_seeds.npz", "confirmed_U_T_correlations", "parameter U_axis_matched_to correlation", "|matched_signed"), ("confirmed_rotations_all_seeds.npz", "confirmed_rotations", "U_axis Z_axis R", "")):
        z = np.load(D / "POH02/results" / f); a = []
        for k in z.files:
            if not k.endswith(end) or z[k].ndim != 2: continue
            q = k.split("|"); key = (q[0], q[1], q[2], q[3], "|".join(q[4:6]), q[6]); p = par[q[1]]
            a += cells(key, z[k], p if end else range(1, 9), p if end else range(1, 9), "")
        r.append(save(f"lab18/{n}.csv.gz", pd.DataFrame(a, columns="seed model frame measure metric stage".split() + col.split()), "%.6f"))
    return r


if __name__ == "__main__":
    F = [globals()[n] for n in (sys.argv[2:] or "lab01 lab10 lab12 lab13 lab14 lab15b lab16 lab18".split())]
    with ProcessPoolExecutor(4) as ex: J = [(f.__name__, ex.submit(f)) for f in F]
    for n, j in J: print(n, j.exception() or j.result())
