"""Scientific coverage, scale and noninferiority summaries from sealed waves."""
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from .common import load_json
from .report import csv_save


def read(path):
    import csv
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def support_summary(output, root):
    records = read(output / "DSCB01/results/support_coverage.csv")
    if not records:
        return []
    anchors = defaultdict(list)
    for r in records:
        keys = tuple(r[m] for m in ("model", "frame", "split", "anchor", "fixed_bank"))
        if r["strict"] == "True":
            anchors[keys].append(int(r["k_neighbors"]))
        else:
            anchors[keys]
    curve = []
    for design in ("True", "False"):
        for split in ("train", "val_d"):
            values = [min(v) if v else np.inf for k, v in anchors.items() if k[4] == design and k[2] == split]
            for n in (32, 64, 128, 256, 512, 1024):
                covered = int(np.sum(np.asarray(values) <= n))
                curve.append(dict(design="fixed bank" if design == "True" else "random stimulus",
                                  split=split, neighbors=n, covered=covered, total=len(values),
                                  fraction=covered / len(values)))
    csv_save(root / "support_vs_neighbors.csv", curve)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for design in ("fixed bank", "random stimulus"):
        for split in ("train", "val_d"):
            subset = [r for r in curve if (r["design"], r["split"]) == (design, split)]
            ax.plot([r["neighbors"] for r in subset], [r["fraction"] for r in subset],
                    label=f"{design}, {split}", marker="o")
    ax.set(xscale="log", ylim=(0, 1.04), xlabel="Candidate neighbor subjects",
           ylabel="Strictly supported anchor fraction", title="DSC-B coverage across local scales")
    ax.set_xticks([32, 64, 128, 256, 512, 1024], ["32", "64", "128", "256", "512", "1024"])
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(root / "support_vs_neighbors.png", dpi=175)
    plt.close(fig)
    return curve


def scales_summary(output, root):
    records = read(output / "DSCC01/results/scale_diagnostics.csv")
    if not records:
        return []
    results = []
    methods = ("FD_0", "FD_1", "FD_2", "FD_supported", "mesh_strict", "mesh_loose", "mesh_cubic",
               "SmoothHess_0", "SmoothHess_1", "SmoothHess_local")
    for split in ("train", "val_d"):
        denominator = sum(r["method"] == "AD" and r["split"] == split for r in records)
        for method in methods:
            errors = [float(r["relative_error"]) for r in records if r["method"] == method and r["split"] == split
                      and r.get("relative_error")]
            result = dict(split=split, method=method, valid=len(errors), denominator=denominator)
            if errors:
                result.update(median_relative_to_point_AD=float(np.median(errors)),
                              q25=float(np.quantile(errors, .25)), q75=float(np.quantile(errors, .75)))
            results.append(result)
    csv_save(root / "scale_error_and_coverage.csv", results)
    val = [row for row in results if row["split"] == "val_d" and row["valid"]]
    if val:
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        med = [r["median_relative_to_point_AD"] for r in val]
        inter = [[v - r["q25"] for v, r in zip(med, val)], [r["q75"] - v for v, r in zip(med, val)]]
        ax.errorbar(np.arange(len(val)), med, yerr=inter, fmt="o", color="#14677f", capsize=3)
        ax.set_xticks(np.arange(len(val)), [f"{r['method']}\n{r['valid']}/{r['denominator']}" for r in val],
                      rotation=30, ha="right", fontsize=8)
        ax.set(ylabel="Relative Frobenius discrepancy", title="DSC-C on VAL-D against point AD")
        fig.savefig(root / "scale_error_and_coverage.png", dpi=175)
        plt.close(fig)
    return results


def proxies_summary(output, root):
    records = []
    for p in sorted((output / "DSCD01/jobs").glob("*/blind.json")):
        metadata = load_json(p)["observations"]
        model = p.parent.name.removesuffix("_s9")
        records.extend(dict(model=model, **row) for row in metadata)
    if not records:
        return []
    counts = []
    for track in ("P1", "P2", "P3"):
        for order in (2, 3, 4):
            group = [r for r in records if r["track"] == track and r["derivative_order"] == order]
            selected = [r for r in group if r.get("selected")]
            counts.append(dict(track=track, order=order, candidates=len(group),
                               converged=sum(r["optimized"] for r in group),
                               val_a_selected=len(selected), val_d_verified=sum(r["val_d"] for r in selected),
                               denominator=30))
    csv_save(root / "proxy_feasibility.csv", counts)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained", sharey=True)
    for m, ax in enumerate(axes, start=2):
        for track, color in zip(("P1", "P2", "P3"), ("#165c91", "#b15336", "#647647")):
            group = [r for r in records if r["derivative_order"] == m and r["track"] == track and r["optimized"]]
            aa = [max(r["roughness"], 1e-12) for r in group]
            pp = [r["val_d_stats"]["upper95"] / max(1e-4, .005 * abs(r["val_d_stats"]["baseline"])) for r in group]
            ax.scatter(aa, pp, label=track, alpha=.45, s=11, color=color)
        ax.axhline(1, lw=1, color="0.4", linestyle="--")
        ax.set(xscale="log", yscale="symlog", title=f"Derivative order {m}", xlabel="TRAIN roughness")
    axes[0].set_ylabel("VAL-D upper bound / tolerance")
    axes[-1].legend()
    fig.savefig(root / "proxy_pareto.png", dpi=175)
    plt.close(fig)
    return counts

def supplementary_results(output, root):
    controls = read(output / "DSC_REF00/results/REF00_summary.csv")
    if controls:
        csv_save(root / "orthogonal_controls.csv", controls)
    matched = read(output / "DSC_MATCHED/matched_measure.csv")
    if matched:
        rows = []
        for family, comparison in sorted({(r["estimator"], r["comparison"]) for r in matched if r.get("estimator")}):
            selected = [r for r in matched if (r.get("estimator"), r.get("comparison")) == (family, comparison)]
            rows.append(dict(estimator=family, comparison=comparison, models=len(selected), panel_size=30,
                             median_cosine=float(np.median([float(r["cosine"]) for r in selected])),
                             median_relative_discrepancy=float(np.median([float(r["relative_mismatch"]) for r in selected]))))
        csv_save(root / "matched_weak_vs_AD_summary.csv", rows)
    bridge = read(output / "DSCE_EVAL/bridge_diagnostics.csv")
    if bridge:
        subject = {}
        for row in bridge:
            if row.get("bridge") == "affine_V_to_T" and row.get("metric") == "ajd":
                subject[row["model"]] = row
        details = [dict(model=m, affine=r["V_to_T_affine_TEST_mse"], cubic=r["V_to_T_cubic_TEST_mse"],
                        direction="V_to_standardized_T", common_anchors=r["common"])
                   for m, r in sorted(subject.items())]
        csv_save(root / "postlock_coordinate_bridge.csv", details)
