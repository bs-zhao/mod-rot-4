"""Summarize completed Lab 15 waves without affecting any candidate selection."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsc.common import DEFAULT_OUT, LAB, PANEL, load_json, sha
from dsc.report import csv_save, pack, verify_zip
from dsc.study_review import support_summary, scales_summary, proxies_summary, supplementary_results


def table(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def truth(value):
    return str(value).lower() == "true"


def choice(row, mode, valid):
    return [r for r in row if r["mode"] == mode and int(r["valid"]) >= valid]


def ut_plot(run, row, dest):
    fig, axes = plt.subplots(5, 6, figsize=(14.5, 11.5), layout="constrained")
    config, frame = row["config"], row["frame"]
    data_suffix = "R" if row["mode"] == "train" else "DEP"
    k_file = f"{config}__{data_suffix}__absolute_UT"
    im = None
    for name, ax in zip(PANEL, axes.flat):
        candidates = (run / "eval" / f"{name}_{frame}_31_31_UT.npz", run / "eval" / f"{name}_{frame}_UT.npz")
        matches = [p for p in candidates if p.is_file()]
        ax.set_title(name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if matches:
            with np.load(matches[0], allow_pickle=False) as f:
                values = f[k_file] if k_file in f else None
            if values is not None:
                im = ax.imshow(values, cmap="viridis", vmin=0, vmax=1)
                continue
        ax.set_facecolor("#ebeff1")
        ax.text(.5, .5, "Unavailable", ha="center", va="center", color="#4b5563", transform=ax.transAxes)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=.65, label="Absolute TEST correlation")
    fig.suptitle(f"{run.name}  ·  {frame}  ·  {config}  ·  {row['passed']}/30", fontsize=13)
    fig.savefig(dest, dpi=175)
    plt.close(fig)


def direct_comparison(output, dest):
    summaries = []
    by_fidelity = {}
    for rid in ("DSCA01", "DSCA02"):
        run = output / rid
        if not (run / "results" / "fixed_coverage.csv").is_file():
            continue
        rows = table(run / "results/fixed_coverage.csv")
        diagnostics = table(run / "results/weak_moment_diagnostics.csv")
        full_rows = table(run / "results/blind_recovery.csv")
        by_fidelity[rid] = full_rows
        for family in sorted({r["estimator"] for r in diagnostics}):
            selected = [r for r in diagnostics if r["estimator"] == family]
            eligible = [r for r in rows if r["config"].startswith(family + "__")]
            def best(mode):
                return max((int(r["passed"]) for r in eligible if r["mode"] == mode), default=0)
            summaries.append(dict(run=rid, estimator=family, jobs=len(selected), best_fixed_train=best("train"),
                                  best_fixed_val_d=best("validation_d"),
                                  median_agreement=float(np.median([float(r["cross_agreement"]) for r in selected])),
                                  validity="invalid_Riesz_rhs_order" if family == "riesz" else "as_registered",
                                  positive_cross_energy=sum(float(r["corrected_energy"]) > 0 for r in selected),
                                  above_zero_ci=sum(float(r["cross_ci90_low"]) > 0 for r in selected)))
    csv_save(dest / "direct_family_comparison.csv", summaries)
    if len(by_fidelity) == 2:
        def positive(rows):
            return {(r["frame"], r["config"], r["mode"], r["model"]) for r in rows if truth(r["passed"]) and not r["config"].startswith("riesz__")}
        overlap = positive(by_fidelity["DSCA01"]) & positive(by_fidelity["DSCA02"])
        cols = {}
        for frame, config, mode, model in overlap:
            cols[frame, config, mode] = cols.get((frame, config, mode), 0) + 1
        csv_save(dest / "fidelity_overlap.csv", [
            dict(frame=f, config=c, mode=m, confirmed_on_both_fidelities=count, denominator=30)
            for (f, c, m), count in sorted(cols.items(), key=lambda item: (-item[1], item[0]))])
    return summaries


def summarize(output, report, tag):
    archive_index = [json.loads(r) for r in (output / "wave_index.jsonl").read_text(encoding="utf-8").splitlines()]
    dest = output / tag
    dest.mkdir(exist_ok=False)
    direct_comparison(output, dest)
    support_summary(output, dest)
    scales_summary(output, dest)
    proxies_summary(output, dest)
    supplementary_results(output, dest)
    handoff, per_model, hard = [], [], []
    for line in archive_index:
        rid = line["run_id"]
        original = output / "archive" / line["archive"]
        verify_zip(original)
        if sha(original) != line["archive_sha"]:
            raise ValueError(f"Archive digest differs for {rid}")
        run = output / rid
        wave = line["wave"]
        fixed = table(run / "results/fixed_coverage.csv")
        best = choice(fixed, "train", 1)
        val = choice(fixed, "validation_d", 1)
        all_model = choice(fixed, "train", 30)
        elite = best[:3] + val[:3]
        if not elite:
            lab_result = None
        else:
            lab_result = table(run / "results/blind_recovery.csv")
        handoff.append(dict(run=rid, wave=wave, completed=line["completed_jobs"], expected=line["expected_jobs"],
                            best_train=best[0] if best else None,
                            best_full_train=all_model[0] if all_model else None, best_val_d=val[0] if val else None,
                            archive=line["archive"], sha=line["archive_sha"]))
        if not lab_result:
            continue
        for n, fixed_row in enumerate(elite):
            label = rid + "_" + fixed_row["mode"] + "_" + str(n + 1)
            selected_rows = [r for r in lab_result if all(r[k] == fixed_row[k] for k in ("frame", "config", "mode"))]
            for row in selected_rows:
                if row["model"] in {"A8L", "A10", "A10L", "A11L"}:
                    why = "unavailable"
                    if row.get("MCC"):
                        fail_gap = float(row["MCC_gap"]) > .05
                        fail_leak = float(row["leak_max"]) >= float(row["threshold"])
                        why = "MCC and leakage" if fail_gap and fail_leak else (
                              "MCC" if fail_gap else "leakage" if fail_leak else "passed")
                    hard.append(dict(run=rid, reason=why, **row))
                per_model.append(dict(run=rid, **row))
            if fixed_row["mode"] == "train" or (val and fixed_row is val[0]):
                ut_plot(run, fixed_row, dest / (label + ".png"))
    csv_save(dest / "per_model_selected_recovery.csv", per_model)
    csv_save(dest / "hard_models.csv", hard)
    csv_save(dest / "waves.csv", handoff)
    report.mkdir(parents=True, exist_ok=True)
    for name in ("waves.csv", "direct_family_comparison.csv", "fidelity_overlap.csv"):
        if (dest / name).is_file():
            (report / name).write_bytes((dest / name).read_bytes())
    def value(row):
        if not row:
            return "—"
        return f"`{row['config']}` {row['passed']}/30"
    content = ["# DSC wave verification and failure review", "",
               "| Run | Jobs | Best fixed TRAIN | Best fixed VAL-D |", "|---|---:|---|---|"]
    for w in handoff:
        content.append(f"| {w['run']} | {w['completed']}/{w['expected']} | {value(w['best_train'])} | {value(w['best_val_d'])} |")
    content.extend(("", "Best configurations in this table are post-lock comparisons on the development panel.",
                    "VAL-D reranking uses different subjects conditional on the same frozen all-context Z.",
                    "Missing and infeasible models stay in the denominator of 30.", "",
                    "The hard-model table lists the actual MCC and leakage gate failures.",
                    "Riesz rows from DSCA01 and DSCA02 are preserved in the immutable archives with an invalidity correction here. The correlated-stimulus exactness test exposed a transpose of the stimulus and latent-test axes on the moment-balancing right-hand side. DSCA03 uses the corrected ordering.",
                    "Subject bootstrap intervals are conditional on the nuisance fit.",
                    "Fidelity overlap reuses the frozen panel and does not count toward T1.", ""))
    (dest / "README.md").write_text("\n".join(content), encoding="utf-8")
    (report / "README.md").write_bytes((dest / "README.md").read_bytes())
    archive = pack(output, dest, sorted(f for f in dest.iterdir() if f.is_file()))
    print(f"Verified supplemental archive {archive} SHA-256 {sha(archive)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--tag", default="DSC_REVIEW")
    args = p.parse_args()
    summarize(args.output_root, LAB / "reports" / args.tag, args.tag)
