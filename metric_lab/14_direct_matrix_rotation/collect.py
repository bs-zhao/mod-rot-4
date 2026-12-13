"""EVALUATION ONLY: figures, small public report, ledger and README_RESULTS.md (rebuilt from reports/*/notes.md; failures are never removed).
usage: collect.py --run-id DMA01 [--lane LABEL=regex ...]"""
import argparse, json, re, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from directrot.io import *
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt


def heat(out, run, row, path):
    from directrot.eval_only.recovery import Eval
    import zipfile, io   # one member at a time: np.load looks names up linearly, which is quadratic for ~200k members
    Z = zipfile.ZipFile(out / run / "results/recovery_correlations.npz"); names = set(Z.namelist()); M = {k: np.load(io.BytesIO(Z.read(k + ".npy"))) for t in PANEL for k in [f"{t}|{row.frame}|{row.spec}|{row.metric}"] if k + ".npy" in names}; d = pd.read_csv(out / run / "results/blind_recovery.csv"); d = d[(d.spec == row.spec) & (d.frame == row.frame) & (d.metric == row.metric)].set_index("toy"); f, ax = plt.subplots(5, 6, figsize=(17, 15))
    for a, t in zip(ax.flat, PANEL):
        a.axis("off")
        if f"{t}|{row.frame}|{row.spec}|{row.metric}" not in M: a.set_title(t + " NA"); continue
        C = M[f"{t}|{row.frame}|{row.spec}|{row.metric}"]; from scipy.optimize import linear_sum_assignment as L; c = L(-np.abs(C))[1]; C = C[:, c]; a.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r"); r = d.loc[t]
        for i in range(len(C)):
            for j in range(len(C)): a.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7 if len(C) > 4 else 9, color="white" if abs(C[i, j]) > .6 else "black")
        a.set_title(f"{t}  {'PASS' if r.passed else 'fail'}  MCC {r.MCC:.2f} (sup {r.supervised_MCC:.2f})  leak {r.leak_max:.2f}", fontsize=9, color="green" if r.passed else "firebrick")
    f.suptitle(f"{run}: {row.metric} | {row.spec} | {row.frame}   (rows = true parameters, columns = matched axes; TEST subjects)"); f.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True); f.savefig(path, dpi=75); plt.close(f)


def table(d, row, seeds=None):
    d = d[(d.spec == row.spec) & (d.frame == row.frame) & (d.metric == row.metric)].set_index("toy"); s = "| 模型 | 监督上限 MCC | MCC | leak_max | 通过 |\n|---|---:|---:|---:|:-:|\n"
    return s + "".join(f"| {t} | {d.supervised_MCC[t]:.3f} | {d.MCC[t]:.3f} | {d.leak_max[t]:.3f} | {'✓' if d.passed[t] else '✗'} |\n" for t in PANEL if t in d.index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run-id", required=True); ap.add_argument("--lane", nargs="*", default=["全部="]); a = ap.parse_args(); _, out = paths(); R = out / a.run_id; rep = LAB / "reports" / a.run_id; rep.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(R / "results/fixed_coverage.csv"); d = pd.read_csv(R / "results/blind_recovery.csv"); S = [f"配置数 {len(c)}，每个配置都在 {d.toy.nunique()}/30 个模型上做了完整盲搜索。\n"]
    for l in a.lane:
        name, rx = l.split("=", 1)
        if rx and not rx.startswith("!") and not c.metric.str.contains(rx).any(): continue          # lane not present in this wave
        q = c[c.metric.str.contains(rx)] if rx and not rx.startswith("!") else c[~c.metric.str.contains(rx[1:])] if rx else c; b = q.iloc[0]; u = d.merge(q[["spec", "frame", "metric"]]).groupby("toy").passed.any()
        S.append(f"**{name}**：最佳固定配置 `{b.metric}` / `{b.spec}` / {b.frame}，通过 **{b.passed}/30**（换用独立 VAL-D 数据在候选解中重选：{b.passed_D}/30）；MCC 中位数 {b.median_MCC:.3f}。事后并集 {int(u.sum())}/30，从未恢复：{'、'.join(u.index[~u]) or '无'}。\n\n{table(d, b)}")
        fig = rep / f"UT_best_{len(S) - 1}.png"; heat(out, a.run_id, b, fig); (R / "figures").mkdir(exist_ok=True); shutil.copy(fig, R / "figures" / fig.name); S.append(f"![{name}]({'reports/' + a.run_id + '/' + fig.name})\n")
    for f in ("fixed_coverage.csv", "failure_categories.csv", "family_ablation.csv", "union_coverage_diagnostic.csv", "per_model_best_diagnostic.csv"): (save_csv(rep / f, pd.read_csv(R / "results" / f).head(300)) if f == "fixed_coverage.csv" else shutil.copy(R / "results" / f, rep / f))
    shutil.copy(R / "hypothesis.md", rep / "hypothesis.md"); (rep / "auto.md").write_text("\n".join(S), encoding="utf-8"); (R / "summary.md").write_text("\n".join(S), encoding="utf-8")
    led = out / "wave_index.jsonl"; seen = [json.loads(x) for x in led.read_text(encoding="utf-8").splitlines()] if led.is_file() else []; man = out / "archive" / f"{a.run_id}_manifest.json"
    seen.append(dict(run=a.run_id, utc=time.strftime("%FT%TZ", time.gmtime()), configs=len(c), models=int(d.toy.nunique()), best=int(c.passed.iloc[0]), best_config=" | ".join(c.iloc[0][["metric", "spec", "frame"]]), archive=json.loads(man.read_text()) if man.is_file() else None)); led.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in seen) + "\n", encoding="utf-8"); print("\n".join(S)[:1500])


def build_readme():
    head = (LAB / "reports/HEAD.md").read_text(encoding="utf-8"); out_ = [head]; c = LAB / "reports/CLOSING.md"; out_ += [c.read_text(encoding="utf-8")] if c.is_file() else []
    for r in json.loads((LAB / "reports/order.json").read_text()):
        out_.append((LAB / "reports" / r / "notes.md").read_text(encoding="utf-8")); f = LAB / "reports" / r / "auto.md"
        if f.is_file(): out_.append("### 自动汇总\n\n" + f.read_text(encoding="utf-8"))
    (LAB / "README_RESULTS.md").write_text("\n\n".join(out_), encoding="utf-8")
