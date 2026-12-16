"""Cross-seed recovery and final fixed-rule deliverables."""
from pathlib import Path
import sys

from common import LAB, OUT, PANEL, archive, json_read, np, read_csv, sha, unseal, verify_zip, write_csv, write_json, write_npz


def sampled_subjects(run, model, split):
    path = run/"jobs"/model/"sampled_rows.npz"
    with np.load(path,allow_pickle=False) as f:
        p = set(f[f"{split}|paired|sid"])
        c = set(f[f"{split}|cartesian|sid"])
        if p != c:
            raise ValueError(f"Measure anchors differ: {run.name}/{model}/{split}")
        return p


def seed_result(root, name="POH02"):
    runs=[root/n for n in ("POH01R","POH02R_s73","POH02R_s101")]
    for run in runs:
        unseal(run)
    source = {r.name:sha(r/"locks/blind_lock.json") for r in runs}
    cfg=json_read(runs[-1]/"manifest/config.json")
    expected_candidates=cfg["candidates"]
    assert json_read(runs[1]/"manifest/config.json")["candidates"]==expected_candidates
    assert all(json_read(r/"manifest/config.json")["models"]==list(PANEL) for r in runs)
    out=root/name
    out.mkdir(exist_ok=True)
    overlap=[]
    for m in PANEL:
        for split in ("train","val_a","val_d"):
            cohorts = [sampled_subjects(r,m,split) for r in runs]
            shared=[len(cohorts[a]&cohorts[b]) for a,b in ((0,1),(0,2),(1,2))]
            assert shared==[0,0,0], (m,split,shared)
            overlap.append(dict(model=m,split=split,seed31=len(cohorts[0]),seed73=len(cohorts[1]),
                                seed101=len(cohorts[2]),overlap31_73=shared[0],overlap31_101=shared[1],
                                overlap73_101=shared[2]))
    rows, all_r, heat, packed = [], {}, {}, []
    for run in runs:
        seed=json_read(run/"manifest/config.json")["seed"]
        for a in read_csv(run/"results/per_model_recovery.csv"):
            if [a["metric"],a["frame"]] in expected_candidates:
                rows.append(a)
        for n, dest in (("all_rotations.npz", all_r),("all_recovery_correlations.npz", heat)):
            with np.load(run/"results"/n,allow_pickle=False) as f:
                for metric,frame in expected_candidates:
                    for m in PANEL:
                        for measure in ("paired","cartesian"):
                            prefix = f"{m}|{frame}|{measure}|{metric}|val_d"
                            labels = ("",) if dest is all_r else ("matched_signed","matched_absolute","signed","margins")
                            for label in labels:
                                key = prefix+"|"+label if label else prefix
                                if key in f:
                                    dest[f"{seed}|{key}"] = f[key]
    def valid(a):
        return bool(a.get("MCC")) and a["status"]=="ok"
    for metric,frame in expected_candidates:
        for measure in ("paired","cartesian"):
            views = [a for a in rows if (a["metric"],a["frame"],a["measure"],a["stage"])==
                     (metric,frame,measure,"val_d")]
            for panel in ("all","L"):
                sample = [a for a in views if panel=="all" or a["model"].endswith("L")]
                sets = {s:{a["model"] for a in sample if a["seed"]==s and a["practical"]=="True"}
                        for s in ("31","73","101")}
                strict={s:{a["model"] for a in sample if a["seed"]==s and a["strict"]=="True"}
                        for s in ("31","73","101")}
                minimum = lambda a,key: min((float(r[key]) for r in a),default=-1.)
                worst_seed=min(sets,key=lambda s:(len(sets[s]),minimum(
                    [a for a in sample if a["seed"]==s and valid(a)],"margin_min")))
                worst_rows=[a for a in sample if a["seed"]==worst_seed and valid(a)]
                good=[a for a in sample if valid(a)]
                packed.append(dict(metric=metric,frame=frame,measure=measure,panel=panel,
                                   denominator=30 if panel=="all" else 15,
                                   **{f"practical_{s}":len(v) for s,v in sets.items()},
                                   **{f"strict_{s}":len(v) for s,v in strict.items()},
                                   common_practical=len(set.intersection(*sets.values())),
                                   common_strict=len(set.intersection(*strict.values())),
                                   min_practical=min(map(len,sets.values())),worst_seed=worst_seed,
                                   worst_margin_min=minimum(good,"margin_min"),
                                   worst_MCC_min=minimum(good,"MCC_min"),
                                   mean_margin=float(np.mean([float(a["margin_mean"]) for a in good])) if good else -1.,
                                   worst_seed_mean_MCC=float(np.mean([float(a["MCC"]) for a in worst_rows])) if worst_rows else None,
                                   worst_seed_max_leak=max((float(a["leak_max"]) for a in worst_rows),default=None),
                                   worst_seed_min_margin=minimum(worst_rows,"margin_min") if worst_rows else None,
                                   missing=(90 if panel=="all" else 45)-len(good)))
    complexity={a["metric"]:int(a["components"]) for a in read_csv(runs[-1]/"registry/candidate_registry.csv")}
    def rank(a):
        return (a["measure"],a["panel"],-a["common_practical"],-a["min_practical"],a["missing"],
                -a["worst_margin_min"],-a["worst_MCC_min"],-a["mean_margin"],complexity[a["metric"]],a["metric"],a["frame"])
    packed.sort(key=rank)
    best = {panel: next(a for a in packed if a["panel"]==panel and a["measure"]=="paired") for panel in ("all","L")}
    final = {(v["metric"],v["frame"]) for v in best.values()}
    exports = {}
    for m in PANEL:
        for metric,frame in final:
            key=f"101|{m}|{frame}|paired|{metric}|val_d"
            if key in all_r:
                exports[f"{m}|{frame}|{metric}"]=all_r[key]
    write_npz(out/"results/final_rotations_seed101.npz",**exports)
    write_npz(out/"results/confirmed_rotations_all_seeds.npz",**all_r)
    write_npz(out/"results/confirmed_UT_all_seeds.npz",**heat)
    write_csv(out/"results/seed_robustness.csv", packed)
    write_csv(out/"results/subject_overlap.csv",overlap)
    write_csv(out/"results/per_model_confirmation.csv",rows)
    baseline = runs[0] / "results/lab14_locked_baseline.csv"
    if baseline.exists():
        (out/"results/lab14_locked_baseline.csv").write_bytes(baseline.read_bytes())
    write_json(out/"manifest/final_selection.json",dict(recommendation=best, default_export_seed=101,
               independent_test_panel=False, intersection_priority=True, source_blind_lock_sha=source))
    for run in runs:
        plots = out/"figures"/run.name
        plots.mkdir(parents=True,exist_ok=True)
        for f in (run/"figures").glob("*.png"):
            (plots/f.name).write_bytes(f.read_bytes())
    z=archive(out,[p for p in out.rglob("*") if p.is_file() and "archive" not in p.relative_to(out).parts])
    place=LAB/"reports"/name
    place.mkdir(parents=True,exist_ok=True)
    for f in (out/"results/seed_robustness.csv",out/"results/subject_overlap.csv",
              out/"results/per_model_confirmation.csv",out/"manifest/final_selection.json"):
        (place/f.name).write_bytes(f.read_bytes())
    write_json(place/"archive.json",dict(file=z.name,sha256=sha(z),local_artifact=str(z)))
    (place / "final_rotations_seed101.npz").write_bytes((out/"results/final_rotations_seed101.npz").read_bytes())
    for i,(metric,frame) in enumerate(expected_candidates,1):
        if (metric,frame) in final:
            for f in (out/"figures"/"POH02R_s101").glob(f"{i:02d}_paired_UT_*.png"):
                (place/f.name).write_bytes(f.read_bytes())
    max_error = max(float(np.linalg.norm(q@q.T-np.eye(len(q)))) for q in all_r.values())
    assert max_error < 1e-8
    verify_zip(z)
    summary = dict(run=out.name, archive=z.name, digest=sha(z), models=len(PANEL), seed=None,
                   fixed_candidates=expected_candidates, final_rotations=len(exports),
                   all_val_d_rotations=len(all_r), max_orth_error=max_error)
    write_json(out/"wave_summary.json",summary)
    write_json(place/"verification.json",summary)
    ledger = sorted((json_read(p) for p in root.glob("*/wave_summary.json")),key=lambda a:a["run"])
    import json
    (root/"wave_index.jsonl").write_text("".join(json.dumps(a)+"\n" for a in ledger),encoding="utf-8")
    final_report(root, best, packed, summary, rows)
    print(z, flush=True)
    return best



def final_report(root, best, stable, summary, rows):
    screening=read_csv(root/"POH01R/results/fixed_coverage.csv")
    first=[r for r in screening if r["stage"]=="val_d"]
    pure=max(int(r["practical"]) for r in first if r["metric"].startswith("UU.global") and r["measure"]=="paired" and r["panel"]=="all")
    maxima={(m,g):max(int(r["practical"]) for r in first if r["measure"]==m and r["panel"]==g)
            for m in ("paired","cartesian") for g in ("all","L")}
    text=[
      "# Lab 18-P 结果",
      "",
      "实用目标采用 MCC ≥ .80、最大非对应相关 ≤ .40、最小参数分离 margin > 0。"
      f"所有实验使用 30 个冻结模型。正式首轮中，实际配对的最佳固定配置达到 {maxima['paired','all']}/30，"
      f"L 子面板最高 {maxima['paired','L']}/15。纯 UU 的最佳值为 {pure}/30。"
      f"历史笛卡尔积在同样点数和搜索预算下最高 {maxima['cartesian','all']}/30，L 最高 {maxima['cartesian','L']}/15。",
      "",
      "[首轮逐固定配置结果](reports/POH01R/fixed_coverage.csv) · [连续指标与历史基线](reports/POH01R/lab14_locked_baseline.csv)",
      "",
      "## 三种子固定配置",
      "",
      "表中各列均为不依据 TEST 选择旋转的 VAL-D 输出。交集统计三个种子均达门槛的同一批模型。",
      "",
      "| 固定规则 | 测度 | 面板 | 实用 31 / 73 / 101 | 实用交集 | 严格 31 / 73 / 101 | 严格交集 |",
      "|---|---|---|---:|---:|---:|---:|",
    ]
    for a in stable:
        p=" / ".join(str(a[f"practical_{s}"]) for s in (31,73,101))
        q=" / ".join(str(a[f"strict_{s}"]) for s in (31,73,101))
        text.append(f"| `{a['metric'].replace(chr(124),'&#124;')}` | {a['measure']} | {a['panel']} | {p} | {a['common_practical']}/{a['denominator']} | {q} | {a['common_strict']}/{a['denominator']} |")
    a,b=best["all"],best["L"]
    text+=["",
           f"全 30 模型固定推荐为 `{a['metric']}`，{a['frame']}，实际配对。其三种子实用交集为 {a['common_practical']}/30，最差种子 MCC 均值 {a['worst_seed_mean_MCC']:.3f}，最差种子的最大泄漏 {a['worst_seed_max_leak']:.3f}，最小 margin {a['worst_seed_min_margin']:.3f}。",
           f"L 组固定推荐为 `{b['metric']}`，{b['frame']}，实用交集 {b['common_practical']}/15。",
           "",
           "同一冻结 TEST 面板用于三次评价。TRAIN、VAL-A、VAL-D 各自在三个种子间逐模型均无被试重叠。"
           "后两轮每模型使用 512 个 TRAIN 被试，每人最多 64 个实际试次。VAL-A 与 VAL-D 每轮各使用 236 个被试。"
           "冻结 Z 来自该被试的原始全 context，属于面板内稳定性检验。",
           "",
           "Lab 14 的既有锁定输出在本协议实用门槛下，TRAIN 输出为 26/30、L 组 13/15，VAL-D 输出为 27/30、L 组 14/15。"
           "该对照使用原来的实际试次代理回归、估计预算及候选。",
           "",
           "共同题库的四个模型逐被试通过真实行核验。等权全题库的两种积分对照达到机器浮点精度。"
           "M4 初版的验证状态在初次锁后复核中更正。POH01R 以 TRAIN 中拟合的同一个 ZI 状态重算两个 VAL 拆分，"
           "1,560 个 TRAIN 旋转逐元素相同。此后全部确认沿用该规则。",
           "",
           "[三种子结果](reports/POH02/seed_robustness.csv) · [逐模型连续指标](reports/POH02/per_model_confirmation.csv) · [被试重叠校验](reports/POH02/subject_overlap.csv) · "
           "[固定公式](FIXED_METRIC.md) · [复现命令](REPRODUCE.md)",
           "",
           f"种子 101 作为预定的矩阵导出，包含 {summary['final_rotations']} 个正交 R。所有 {summary['all_val_d_rotations']} 个确认矩阵的最大正交误差为 {summary['max_orth_error']:.2e}。",
           "",
           "[R 矩阵 NPZ](reports/POH02/final_rotations_seed101.npz) · [完整汇总 ZIP 校验](reports/POH02/archive.json)",
    ]
    if a["common_practical"]<30 and b["common_practical"]<15:
        text+=["","两个实用全覆盖目标均未达到。"]
    if not any(max(int(r["strict"]) for r in first if r["panel"]=="all" and r["measure"]==m)==30 for m in ("paired","cartesian")) and not any(max(r[f"strict_{s}"] for s in (31,73,101))==30 for r in stable if r["panel"]=="all"):
        text+=["","严格 T0 未达到，T1 未启动。"]
    path=LAB/"README_RESULTS.md"
    path.write_text("\n".join(text)+"\n",encoding="utf-8")
    log=LAB/"EXPERIMENT_LOG.md"
    current=log.read_text(encoding="utf-8").rstrip()
    heading="## POH02 汇总归档"
    if heading not in current:
        log.write_text(current+f"\n\n{heading}\n\n两组新种子和 POH01R 已完成固定规则复评。汇总 ZIP 为 `{summary['archive']}`，"
                       f"SHA-256 为 `{summary['digest']}`。按停止规则封存。\n",encoding="utf-8")


if __name__=="__main__":
    seed_result(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
