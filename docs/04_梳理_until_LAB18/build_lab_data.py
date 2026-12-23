"""Copies the key result tables of every lab into labXX/ and condenses the very large ones.  Originals stay untouched in metric_lab/.
Run from the repository root:  python "docs/04_梳理_until_LAB18/build_lab_data.py"   Writes data_sources.csv (file -> original)."""
import csv, json, shutil
from pathlib import Path
import numpy as np, pandas as pd
ROOT, H = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent
ML = ROOT / "metric_lab"; src = []
N = {k: next(ML.glob(k + "_*")) for k in "02 03 04 05 06 07 08 09 10 11 12 13 14 16 17 18".split()}
N["15a"], N["15b"] = ML / "15_z_bending", ML / "15_data_supported_curvature"


def cp(lab, *files):
    for f in files:
        f, name = f if isinstance(f, tuple) else (f, Path(f).name)
        d = H / f"lab{lab}"; d.mkdir(exist_ok=True); shutil.copyfile(N[lab] / f, d / name)
        src.append((f"lab{lab}/{name}", (N[lab] / f).relative_to(ROOT).as_posix(), "copy"))


def out(lab, name, df, origin, how):
    d = H / f"lab{lab}"; d.mkdir(exist_ok=True); df.to_csv(d / name, index=False, float_format="%.4g"); src.append((f"lab{lab}/{name}", origin, how))


cp("02", ("results/fuse_results.txt", "fusion_F1_F2_F3.txt"), ("results/tfree_results.txt", "blind_parameter_choice.txt"), ("results/frozen_results.txt", "frozen_test_new_networks.txt"),
   ("results/newmet_results.txt", "other_metrics.txt"), ("results/big_grid/analysis.txt", "big_grid_analysis_network1.txt"), ("results/big_grid/analysis_r2.txt", "big_grid_analysis_network2.txt"),
   ("results/big_grid/replicate_table.txt", "big_grid_both_networks.txt"), *[f"figures/heatF_{t}.png" for t in ("C1", "C2", "C3", "CR4")])
cp("03", ("results/class_B/eval2_counts.csv", "pass_counts_binary.csv"), ("results/class_C/eval2_counts.csv", "pass_counts_continuous.csv"), ("results/class_B/eval2_metric_pass.csv", "metric_pass_binary.csv"),
   ("results/class_C/eval2_metric_pass.csv", "metric_pass_continuous.csv"), ("results/key_metrics_pearson_toys.csv", "key_metrics_pearson.csv"), "results/z_to_t_regression_summary.csv")
cp("04", "results/successful_cells.csv", "results/figures/tu_heatmaps_C3.png", "results/figures/tu_heatmaps_CR4.png")
cp("05", "selected_metrics.csv", "results/summary_by_metric.csv")
d = pd.read_csv(N["06"] / "results/pass_summary.csv.gz"); d = d[(d.channel == "L") & (d.Q == "Q01") & (d.method == "AD")]; d["CR"] = d.model.str.startswith("CR")
g = d.groupby("metric").apply(lambda q: pd.Series(dict(libraries=len(q), analytic_C=q[~q.CR].or_marginal.sum(), decoder_C=q[~q.CR].inf_marginal.sum(), both_C=q[~q.CR].marginal_both.sum(),
    analytic_CR=q[q.CR].or_marginal.sum(), decoder_CR=q[q.CR].inf_marginal.sum(), both_CR=q[q.CR].marginal_both.sum(), both_all=q.marginal_both.sum()))).reset_index().sort_values("both_all", ascending=False)
out("06", "metric_pass_counts.csv", g, "metric_lab/06_wave1_screen/results/pass_summary.csv.gz", "libraries passed per metric (logit channel, Q01, automatic differentiation, 0/15/75/90 degree criterion)")
cp("07", "results/class_pass_counts.csv", "results/fourway.csv", "results/failure_table.csv", "results/representation_diagnostics.csv", "results/figures/bridge_interpolation.png")
cp("08", "results/blind_coverage.csv", "results/blind_library_coverage.csv", "results/oracle_metric_practical.csv", "results/inference_estimator_comparison.csv", ("results/figures/fig1_TU_heatmaps_E02.png", "TU_heatmaps_E02.png"))
cp("09", "results/finalist_coverage.csv", "results/coverage.csv", "results/oracle_summary.csv", "results/final_selection.csv", "results/algorithm_lock.json", ("results/figures/fig7_blind_heatmaps.png", "blind_heatmaps.png"))
cp("10", "results/coverage.csv", "results/confirmation_runs.csv", "results/gap2_summary.csv", "results/oracle_global.csv", "results/deployment_readout_dev.csv", "results/algorithm_lock_W4.json", ("results/figures/fig1_heatmaps_s9.png", "heatmaps_s9.png"))
d = pd.read_csv(N["10"] / "results/confirmation_recovery.csv")
g = d.groupby(["cid", "Q", "variant", "toy", "train_seed"]).agg(runs=("MCC", "size"), passed=("pass_lab05", "sum"), MCC=("MCC", "median"), MCC_min=("MCC_min", "median"), leak_max=("leak_max", "median"), supervised_MCC=("supervised_MCC", "first")).reset_index()
out("10", "confirmation_by_network.csv", g, "metric_lab/10_wave4_2_fourth_wave/results/confirmation_recovery.csv", "9 runs of each new network condensed to one row")
cp("11", "results/summary.csv", "results/runs.csv")
cp("12", ("results/W5pilot/coverage.csv", "blind_coverage_W5pilot.csv"), ("results/W5col/coverage.csv", "blind_coverage_W5col.csv"))
d = pd.read_csv(N["12"] / "results/W5pilot/oracle_coverage.csv"); out("12", "true_function_global_search.csv", d.groupby(["metric", "variant"]).all_pass.sum().reset_index(name="models_passed_of_30").sort_values("models_passed_of_30", ascending=False), "metric_lab/12_functional_structure/results/W5pilot/oracle_coverage.csv", "models passed per metric")
d = pd.read_csv(N["12"] / "results/W5pilot/screen_rank.csv"); out("12", "local_sweep_top100.csv", d.sort_values(["both", "I", "O"], ascending=False).head(100), "metric_lab/12_functional_structure/results/W5pilot/screen_rank.csv", "100 best of 2158 rows; O = true function, I = decoder, both = both pass")
cp("13", ("results/W6A/fixed_coverage.csv", "W6A_blind_coverage.csv"), ("results/W6B/fixed_coverage.csv", "W6B_blind_coverage.csv"), ("figures/W6C_UT_all30_best.png", "W6C_UT_all30_best.png"), ("results/W6D/alt_parameters.csv", "W6D_alternative_parameters.csv"),
   *[(f"results/{r}/coverage_i{s}_s{s}.csv", f"{r}_blind_coverage_seed{s}.csv") for r in ("W6C", "W6D", "W6D_ref") for s in (31, 73, 101) if (N["13"] / f"results/{r}/coverage_i{s}_s{s}.csv").exists()])
rows = []
for f in sorted((N["14"] / "results").glob("*_blind_recovery.csv.gz")):
    d = pd.read_csv(f, usecols=["toy", "frame", "spec", "metric", "MCC", "leak_max", "passed"]); w = f.name.replace("_blind_recovery.csv.gz", "")
    g = d.groupby(["frame", "spec", "metric"]).agg(models=("toy", "nunique"), strict_passed=("passed", "sum"), median_MCC=("MCC", "median"), worst_leak=("leak_max", "max")).reset_index()
    g["uses_Z_distribution"] = g.metric.str.contains("ZI"); g.insert(0, "wave", w); g["configs_in_wave"] = len(g)
    rows += [q.sort_values(["strict_passed", "median_MCC"], ascending=False).head(10) for _, q in g[g.models == 30].groupby("uses_Z_distribution")]
out("14", "best_configs_by_wave.csv", pd.concat(rows), "metric_lab/14_direct_matrix_rotation/results/*_blind_recovery.csv.gz", "10 best configurations of every wave, with and without Z-distribution terms, strict standard")
cp("14", ("reports/DMR01/coverage.csv", "resampling_strict_coverage.csv"), ("reports/DMR01/passes_per_model.csv", "resampling_strict_by_model.csv"), ("reports/DM00/chance_level.csv", "random_rotation_strict.csv"))
for f, n in (("practical_all_runs.csv", "final_method_all_runs.csv"), ("baseline.csv", "random_and_supervised_baseline.csv"), ("recovered_correlations.png", "recovered_correlations.png")):
    shutil.copyfile(ROOT / "docs/03_final_summary" / f, H / "lab14" / n); src.append((f"lab14/{n}", f"docs/03_final_summary/{f}", "copy"))
cp("15a", "results_bend_all_runs.csv", "results_dose.csv", "results_ladder.csv", "results_recovery.csv", "results_whiten.csv", "results_Z3.csv")
cp("15b", ("reports/DSC_HANDOFF/waves.csv", "waves.csv"), ("reports/DSC_HANDOFF/direct_family_comparison.csv", "direct_family_comparison.csv"), *[(f"reports/{r}/fixed_coverage.csv", f"{r}_coverage.csv") for r in "DSCA01 DSCA02 DSCA03 DSCC01 DSCC02 DSCD01 DSCE01 DSCF01 DSCF02".split()])
shutil.copyfile(ROOT / "docs/03_final_summary/lab15_dsc_rescored.csv", H / "lab15b/all_configs_rough_and_higher.csv"); src.append(("lab15b/all_configs_rough_and_higher.csv", "docs/03_final_summary/lab15_dsc_rescored.csv", "copy"))
cp("16", ("reports/ORTHO01/summary.csv", "orthogonal_feasibility.csv"), ("reports/ORTHO01/test_oracle.csv", "orthogonal_feasibility_by_model.csv"), ("reports/O02r1/legacy_summary.csv", "metrics_passing_on_true_function.csv"), ("reports/O02r1/paired_summary.csv", "true_function_vs_decoder.csv"),
   ("reports/O03/angular_stability.csv", "angular_stability.csv"), ("reports/O04/pullback_summary.csv", "pullback_summary.csv"), ("reports/O05/summary.csv", "kurtosis_three_subsamples.csv"), ("reports/O06/summary.csv", "local_information.csv"))
cp("17", ("reports/CI_SYNTHESIS/three_seed_coverage.csv", "three_seed_strict_coverage.csv"), ("reports/CI_SYNTHESIS/affine_condition_summary.csv", "which_distortion_breaks_metrics.csv"), ("reports/CI00/coverage.csv", "eight_metrics_on_true_function.csv"),
   ("reports/CI_B_audit/random_gate.csv", "random_gate.csv"), ("reports/CI_B_audit/shape_distance.csv", "metric_shape_distance.csv"), ("reports/CI_E_oracle/coverage.csv", "oracle_transport.csv"))
cp("18", ("reports/POH02/seed_robustness.csv", "seed_robustness.csv"), ("reports/POH01R/fixed_coverage.csv", "first_round_all_configs.csv"), ("reports/POH02/subject_overlap.csv", "subject_overlap.csv"), ("reports/POH02/03_paired_UT_panel.png", "paired_UT_panel.png"))
d = pd.read_csv(N["18"] / "reports/POH02/per_model_confirmation.csv"); d = d[d.stage == "val_d"]
d["rough"] = (d.MCC_min > .55) & (d.margin_min > 0)
out("18", "confirmation_by_model.csv", d[["model", "seed", "frame", "measure", "metric", "MCC", "MCC_min", "leak_max", "margin_min", "supervised_MCC", "rough", "practical", "strict"]], "metric_lab/18_paired_observation_hessian/reports/POH02/per_model_confirmation.csv", "VAL-D rows, main columns; rough standard added")
shutil.copyfile(ROOT / "docs/03_final_summary/lab17_18_rescored.csv", H / "lab18/lab17_18_rough_and_higher.csv"); src.append(("lab18/lab17_18_rough_and_higher.csv", "docs/03_final_summary/lab17_18_rescored.csv", "copy"))

with open(H / "data_sources.csv", "w", newline="", encoding="utf-8") as g:
    w = csv.writer(g, lineterminator="\n"); w.writerow(["file", "original", "how"]); w.writerows(src)
print(len(src), "files")
