"""Numbers extracted from every saved network run in outputs/nn (checkpoints and figures stay local).  Run from the repository root:
python "docs/04_梳理_until_LAB18/toy_models/extract_networks.py" """
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; O = HERE / "networks"; O.mkdir(exist_ok=True)
main = set(pd.read_csv(HERE / "networks_beta_r2.csv").run_folder); gz = dict(method="gzip", mtime=0)
runs, hist, reg, zst, zco, sup, ut, mle, oz = ([] for _ in range(9)); skipped = []
for d in sorted((ROOT / "outputs/nn").glob("*/*/repeat*")):
    rel = d.relative_to(ROOT).as_posix()
    if not (d / "config.json").exists() or not (d / "s3_train/summary.json").exists(): skipped.append(rel); continue
    c, s = (json.loads((d / f).read_text(encoding="utf-8")) for f in ("config.json", "s3_train/summary.json")); m = c["model"]
    key = dict(model=m, beta=c["beta"], repeat=c["repeat"], run=c["condition"]); r = key | dict(final_network=rel in main) | {k: c.get(k) for k in ("latent_dim", "context_min", "context_max", "lambda_sparse", "batch_size", "learning_rate", "max_epochs", "patience", "train_seed", "split_seed")} | dict(best_epoch=s["best_epoch"])
    for q in ("validation", "test"): r |= {f"{q}_{k}": v for k, v in s[f"{q}_metrics"].items()}
    f = d / "s5_extract_z/latent.npz"
    if rel not in main and f.exists():
        z = np.load(f); q = np.full(len(z["z"]), "", object)
        for sp in ("train", "validation", "test"): q[z[sp + "_ids"]] = sp
        oz.append(pd.DataFrame(key | dict(subject=np.arange(len(q)), split=q) | {f"Z{i+1}": z["z"][:, i] for i in range(z["z"].shape[1])}))
    names = None
    f = d / "s7_regression/s12__full_z_ridge.csv"
    if f.exists(): t = pd.read_csv(f); names = list(t.parameter); r |= dict(T_test_r2_mean=t.test_r2.mean(), T_test_r2_min=t.test_r2.min()); reg.append(t.assign(**key))
    h = pd.read_csv(d / "s3_train/history.csv"); r["epochs"] = len(h); hist.append(h.assign(**key))
    f = d / "s6_z_diagnostics/z_statistics.csv"
    if f.exists(): t = pd.read_csv(f); r["collapsed_dimensions"] = int((t.posterior_kl_mean < .05).sum()); zst.append(t.assign(**key))
    f = d / "s6_z_diagnostics/z_correlations_test.csv"
    if f.exists(): zco.append(pd.read_csv(f).melt(id_vars="axis", var_name="with_axis", value_name="correlation").assign(**key))
    for frame, sd in (("s9", "s8_supervised_rotation"), ("s9_2", "s8_2_supervised_rotation")):
        f = d / sd / "rotation.npz"
        if not f.exists(): continue
        z = np.load(f); R = z["R"]
        sup += [key | dict(frame=frame, U_axis=i + 1, Z_axis=j + 1, R=R[i, j]) for i in range(len(R)) for j in range(len(R))]
        t = pd.read_csv(d / sd / "rz_vs_t_correlation.csv"); A = np.abs(t.iloc[:, 1:].to_numpy()); r[f"supervised_MCC_{frame}"] = np.diag(A).mean(); r[f"supervised_largest_nonmatched_{frame}"] = (A - 2 * np.eye(len(A))).max()
        ut.append(t.melt(id_vars=t.columns[0], var_name="U_axis", value_name="correlation").rename(columns={t.columns[0]: "parameter"}).assign(frame=frame, **key))
    runs.append(r)
for f in sorted((ROOT / "outputs/models/precheck").glob("*/s2_precheck__recovery.csv")):
    t = pd.read_csv(f); P = [c[:-5] for c in t if c.endswith("_true")]
    if f.parent.name != "A5": mle += [pd.DataFrame(dict(model=f.parent.name, subject=t.subject_id, parameter=p, true=t[p + "_true"], estimated=t[p + "_mle"])) for p in P]
def save(n, x):
    d = pd.concat(x) if isinstance(x[0], pd.DataFrame) else pd.DataFrame(x); k = [c for c in ("model", "beta", "repeat", "run", "frame") if c in d]
    d[k + [c for c in d if c not in k]].to_csv(O / n, index=False, float_format="%.6g", **(dict(compression=gz) if n.endswith("gz") else {})); print(n, d.shape)
save("all_runs.csv", runs); save("training_history.csv.gz", hist); save("T_from_Z_regression.csv", reg); save("Z_axis_statistics.csv", zst); save("Z_axis_correlations.csv", zco)
save("supervised_rotations.csv", sup); save("supervised_U_T_correlations.csv", ut); save("mle_recovery_by_subject.csv.gz", mle)
for a in range(3): save(f"other_networks_Z_by_subject_part{a+1}.csv.gz", oz[a::3])
print("no training summary:", skipped)
