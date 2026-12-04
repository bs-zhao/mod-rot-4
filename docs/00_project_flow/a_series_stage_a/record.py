"""Rebuild the Stage A tracking files from the S1-S7 outputs on disk (read-only on them)."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent  # run the copy in outputs/a_series_stage_a/
ROOT = HERE.parents[1]
OUT = ROOT / "outputs"
# toy: (k, beta_start, full-Z TEST R2 threshold, max_epochs)
TABLE = {
    "A1": (2, .001, .65), "A1L": (2, .006, .65), "A2": (3, .00067, .70), "A2L": (3, .024, .70),
    "A3": (2, .001, .65), "A3L": (2, .006, .65), "A5": (4, .0005, .70), "A5L": (4, .018, .70),
    "A6": (4, .0005, .70), "A6L": (4, .009, .70), "A7": (2, .001, .65), "A7L": (2, .006, .65),
    "A8": (4, .0005, .65), "A8L": (4, .003, .65), "A9": (4, .0005, .70), "A9L": (4, .018, .70),
    "A10": (4, .0005, .65), "A10L": (4, .003, .65), "A11": (4, .0005, .65), "A11L": (4, .003, .65),
}
MAX_ATTEMPTS = 8


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


attempts, selected, summary = [], {}, []
for toy, (k, start, thr) in TABLE.items():
    row = dict(toy=toy, s2_r="NA", s2_min_r="NA", s2_status="NOT_RUN", beta_start=start,
               attempts=0, beta_selected="NA", test_r2="NA", min_r2="NA", gate=thr,
               run_path="NA", status="NOT_STARTED", reason="")
    summary.append(row)
    pre = OUT / "models/precheck" / toy / "s2_precheck__report.json"
    if not pre.is_file():
        continue
    report = load(pre)
    data = OUT / "models/generate" / toy / "s1_generate__dataset.npz"
    assert report["dataset_sha256"] == sha(data), toy
    rec = report["checks"]["parameter_recovery"]
    row.update(s2_r=rec["pearson_r"], s2_min_r=min(rec["pearson_r"]),
               s2_status="PASS" if report["qualified"] else "FAIL")
    base = dict(toy=toy, variant="L" if toy.endswith("L") else "choice", k=k,
                dataset_path=rel(data), dataset_sha256=report["dataset_sha256"],
                precheck_path=rel(pre), precheck_sha256=sha(pre), mle_r=rec["pearson_r"],
                fisher_full_rank_fraction=report["checks"]["fisher_information"]["full_rank_fraction"],
                qualified=report["qualified"], threshold=thr)
    if not report["qualified"]:
        failed = [n for n, r in zip(rec["parameter_names"], rec["pearson_r"]) if r < rec["threshold_r"]]
        reason = f"S2 MLE r < {rec['threshold_r']} for {', '.join(failed) or 'a non-recovery check'}"
        row.update(status="S2_FAIL", reason=reason)
        attempts.append(dict(base, status="S2_FAIL", error=reason))
        continue
    runs = []
    for cfg in (OUT / "nn" / toy).glob("*/repeat01/config.json"):
        runs.append((load(cfg), cfg.parent))
    for i, (cfg, folder) in enumerate(sorted(runs, key=lambda r: -r[0]["beta"])):
        s7 = folder / "s7_regression/s7__linear_summary.json"
        ckpt = folder / "s3_train/checkpoint.pt"
        att = dict(base, attempt_index=i, beta=cfg["beta"], condition=folder.parent.name,
                   run_path=rel(folder))
        row["attempts"] = i + 1
        if not s7.is_file():
            att["status"] = "INCOMPLETE"
            attempts.append(att)
            row.update(status="NOT_STARTED", reason="a run is incomplete")
            continue
        result = load(s7)
        latent = folder / "s5_extract_z/latent.npz"
        metrics = load(folder / "s4_evaluate/metrics.json")
        names = [r["parameter"] for r in result["results"]]
        r2 = [r["test_r2"] for r in result["results"]]
        diag = load(folder / "s7_regression/s12__diagnostics.json")
        assert result["model"] == toy and result["latent_dim"] == k and len(r2) == k
        assert result["source_checkpoint_sha256"] == sha(ckpt)
        assert diag["source_latent_sha256"] == sha(latent)
        assert diag["full_z_ridge"]["test_r2"] == r2
        passed = min(r2) >= thr
        att.update(checkpoint_sha256=sha(ckpt), latent_sha256=sha(latent),
                   best_epoch=metrics["best_epoch"], epochs=metrics["epochs"],
                   validation_metrics=metrics["validation"], test_metrics=metrics["test"],
                   parameters=names, test_r2=r2, min_r2=min(r2),
                   status="S7_PASS" if passed else "S7_BELOW_THRESHOLD")
        attempts.append(att)
        if passed:
            selected[toy] = dict(
                model=toy, k=k, beta=cfg["beta"], settings=cfg, first_passing_attempt=i,
                dataset_sha256=base["dataset_sha256"], precheck_sha256=base["precheck_sha256"],
                checkpoint=rel(ckpt), checkpoint_sha256=att["checkpoint_sha256"],
                latent=rel(latent), latent_sha256=att["latent_sha256"],
                s7_summary=rel(s7), s7_summary_sha256=sha(s7),
                parameters=names, test_r2=r2, min_r2=min(r2))
            row.update(status="STAGE_A_PASS", beta_selected=cfg["beta"], test_r2=r2,
                       min_r2=min(r2), run_path=rel(folder), reason="")
            break
        exhausted = i + 1 >= MAX_ATTEMPTS
        row.update(status="STAGE_A_UNRESOLVED" if exhausted else "NOT_STARTED",
                   reason=f"best attempt so far below gate; latest min R2={min(r2):.4f}")

commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
plan_path = HERE / "plan.json"
if not plan_path.exists():
    plan_path.write_text(json.dumps(dict(
        code_commit=commit, order=list(TABLE),
        table={t: dict(k=v[0], beta_start=v[1], threshold=v[2],
                       max_epochs=5000 if t.endswith("L") else 500) for t, v in TABLE.items()},
        seeds=dict(data=20261006, design=20261023, precheck=20261006, train=31, split=31, repeat=1),
        retry=dict(rule="halve beta", max_attempts=MAX_ATTEMPTS),
        fixed=dict(lambda_sparse=0, batch_size=128, learning_rate=.0005, weight_decay=0,
                   context=[.25, .80], patience=50, min_delta=0),
        environment="PYTHONUTF8=1 (S7 prints non-GBK characters)"), indent=2), encoding="utf-8")

# S2 failures of superseded designs stay in the attempt log.
for old in sorted((HERE / "archive").glob("*/precheck/s2_precheck__report.json")):
    report = load(old)
    rec = report["checks"]["parameter_recovery"]
    attempts.insert(0, dict(toy=report["model_id"], design=old.parents[1].name,
                            dataset_sha256=report["dataset_sha256"], precheck_path=rel(old),
                            precheck_sha256=sha(old), mle_r=rec["pearson_r"],
                            qualified=report["qualified"], status="S2_FAIL",
                            error="superseded design"))

keys = list(dict.fromkeys(key for a in attempts for key in a))
with (HERE / "attempts.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, keys, restval="")
    writer.writeheader()
    writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                      for k, v in a.items()} for a in attempts)
(HERE / "selected_runs.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
with (HERE / "final_summary.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, list(summary[0]))
    writer.writeheader()
    writer.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()}
                     for r in summary)


def fmt(value):
    if isinstance(value, list):
        return ", ".join(f"{v:.4f}" for v in value)
    return f"{value:.4f}" if isinstance(value, float) and value > .05 else str(value)


lines = ["# A-series Stage A campaign", "",
         "| Toy | S2 r | S2 | beta start | attempts | beta selected | Full-Z TEST R2 | min R2 | gate | status |",
         "|---|---|---|---:|---:|---:|---|---:|---:|---|"]
for r in summary:
    lines.append(f"| {r['toy']} | {fmt(r['s2_r'])} | {r['s2_status']} | {r['beta_start']} | "
                 f"{r['attempts']} | {r['beta_selected']} | {fmt(r['test_r2'])} | "
                 f"{fmt(r['min_r2'])} | {r['gate']:.2f} | {r['status']} |")
lines += [""] + [f"- {r['toy']}: {r['reason']} (run: {r['run_path']})"
                 for r in summary if r["reason"]]
(HERE / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:7]))
