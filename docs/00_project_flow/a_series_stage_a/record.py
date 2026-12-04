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


# --- beta registry for every model (original C/CR primary runs are only read) ---
OLD_RUNS = {
    "C1": "beta0p0005_lambda0_ctx0p25to0p8_L4_a73b15c147", "C2": "beta0p0005_lambda0_ctx0p25to0p8_L4_a73b15c147",
    "C3": "beta0p0005_lambda0_ctx0p25to0p8_L6_99df1d7a92", "CR3": "beta0p0005_lambda0_ctx0p25to0p8_L4_a73b15c147",
    "CR4": "beta0p0005_lambda0_ctx0p25to0p8_L3_09fe72d2fe", "CR5": "beta0p0005_lambda0_ctx0p25to0p8_L3_09fe72d2fe",
    "C1L": "beta0p018_lambda0_ctx0p25to0p8_L4_694ebc0d12", "C2L": "beta0p018_lambda0_ctx0p25to0p8_L4_694ebc0d12",
    "C3L": "beta0p006_lambda0_ctx0p25to0p8_L6_4ade5ca369", "CR3L": "beta0p003_lambda0_ctx0p25to0p8_L4_f7b516956e",
    "CR4L": "beta0p001_lambda0_ctx0p25to0p8_L3_d0bd42a54e", "CR5L": "beta0p006_lambda0_ctx0p25to0p8_L3_db03bec16e",
}


def old_regression(toy, folder):
    """Saved S7 if present; otherwise the same ridge_probe in memory, writing nothing."""
    s7 = folder / "s7_regression/s7__linear_summary.json"
    if s7.is_file():
        result = load(s7)
        assert result["source_checkpoint_sha256"] == sha(folder / "s3_train/checkpoint.pt")
        return ([r["parameter"] for r in result["results"]],
                [r["test_r2"] for r in result["results"]], "S7 文件")
    import sys
    import numpy as np
    sys.path.insert(0, str(ROOT / "nn" / "src"))
    from modrot4_nn.analysis import param_names, ridge_probe
    latent = np.load(folder / "s5_extract_z/latent.npz")
    data = OUT / "models/generate" / toy / "s1_generate__dataset.npz"
    assert str(latent["dataset_sha256"]) == sha(data)
    assert str(latent["checkpoint_sha256"]) == sha(folder / "s3_train/checkpoint.pt")
    fit = ridge_probe(np.asarray(latent["z"], float), np.asarray(np.load(data)["parameters"], float),
                      latent["train_ids"], latent["validation_ids"], latent["test_ids"])
    return list(param_names(toy)), [float(v) for v in fit["test_r2"]], "内存计算（无 S7 文件）"


def per_parameter(names, values):
    return ", ".join(f"{n}={v:.3f}" for n, v in zip(names, values))


doc = ["# 06 — 全部模型最终使用的 β", "",
       "本文件由 `outputs/a_series_stage_a/record.py` 从磁盘上的运行结果生成，不要手改。",
       "判定：用全部 Z 做 Ridge 线性回归（S7），**每一个** T 维度的 TEST R² 都达到门槛才算通过。",
       "门槛：C 系列和线性于 T 的 A 模型 0.70；CR 系列和非线性于 T 的 A 模型 0.65。",
       "所有运行：λ=0，batch 128，lr 5e-4，context 0.25–0.80，patience 50，train/split seed 31，repeat 1。", "",
       "## 原有 C / CR 系列（主运行，只读，未重新训练）", "",
       "choice 版统一 β=0.0005；L 版的 β 是当时不看 T、按验证 R² 扫描选定的（见 [02 测试床](02_test_beds.md) 1.2 节）。", "",
       "| 模型 | dim Z | **β** | TEST R²（各参数） | min R² | 门槛 | 结果 | 来源 | 运行目录 `outputs/nn/<模型>/…` |",
       "|---|---:|---:|---|---:|---:|---|---|---|"]
for toy, name in OLD_RUNS.items():
    folder = OUT / "nn" / toy / name / "repeat01"
    cfg = load(folder / "config.json")
    names, values, source = old_regression(toy, folder)
    gate = .65 if toy.startswith("CR") else .70
    doc.append(f"| {toy} | {cfg['latent_dim']} | **{cfg['beta']:g}** | {per_parameter(names, values)} | "
               f"{min(values):.3f} | {gate:.2f} | {'通过' if min(values) >= gate else '未过'} | {source} | `{name}` |")
doc += ["", "## A 系列（按指引顺序训练，冻结第一个通过的 β）", "",
        "起始 β = 参照模型 β × 参照维数 / 本模型维数（见 [05 指引](05_A_series_stage_a_README.md) 第 3 节）；不过关则减半。", "",
        "| 模型 | dim Z | 起始 β | **最终 β** | 试过的 β（min R²） | TEST R²（各参数） | 门槛 | 状态 | logit |",
        "|---|---:|---:|---:|---|---|---:|---|---|"]
for row in summary:
    toy = row["toy"]
    tried = "; ".join(f"{a['beta']:g} ({a['min_r2']:.3f})" for a in attempts
                      if a.get("toy") == toy and "min_r2" in a)
    chosen = selected.get(toy)
    manifest = OUT / "models/generate" / toy / "s1_generate__manifest.json"
    if manifest.is_file():
        t = load(manifest).get("logit_transform")
        logit_text = f"{t['scale']:g}·(源−{t['offset']:g})" if t else "源公式"
    else:
        logit_text = "—"
    state = {"STAGE_A_PASS": "通过", "S2_FAIL": "precheck 未过", "STAGE_A_UNRESOLVED": "8 次均未过"}.get(
        row["status"], "进行中" if row["s2_status"] == "PASS" else "未开始")
    final = f"**{chosen['beta']:g}**" if chosen else "—"
    r2 = per_parameter(chosen["parameters"], chosen["test_r2"]) if chosen else "—"
    doc.append(f"| {toy} | {TABLE[toy][0]} | {TABLE[toy][1]:g} | {final} | {tried or '—'} | {r2} | "
               f"{TABLE[toy][2]:.2f} | {state} | {logit_text} |")
doc += ["", "A4 / A4L 因只有 c·d 可辨识，已从注册表删除。logit 改动的原因见 [A 系列定义](../../models/A_SERIES.md)。"]
(ROOT / "docs/00_project_flow/06_beta_registry_README.md").write_text("\n".join(doc) + "\n", encoding="utf-8")
