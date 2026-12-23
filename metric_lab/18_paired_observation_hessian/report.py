"""Wave archive, quality plots and public-sized report tables."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (LAB, PANEL, archive, json_read, np, read_csv, sha, unseal, verify_zip,
                    write_csv, write_json, write_npz)


def chart_grid(path, models, panels, title):
    cols = 5 if len(models) > 1 else 1
    rows = (len(models)+cols-1)//cols
    fig,axes = plt.subplots(rows,cols,figsize=(2.15*cols,2.02*rows+0.65),squeeze=False,layout="constrained")
    cm = plt.get_cmap("RdBu_r")
    for ax, toy in zip(axes.ravel(),models):
        ax.set_title(toy,fontweight="semibold",fontsize=9)
        if toy not in panels:
            ax.text(.5,.5,"Unavailable",ha="center",va="center",transform=ax.transAxes)
            ax.set_axis_off()
            continue
        v=panels[toy]
        ax.imshow(v,cmap=cm,vmin=-1,vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("Matched U",fontsize=6)
        ax.set_ylabel("True T",fontsize=6)
        for i,j in np.ndindex(v.shape):
            ax.text(j,i,f"{v[i,j]:.2f}",va="center",ha="center",fontsize=6 if len(v)>4 else 7,
                    color="white" if abs(v[i,j])>.65 else "#14233b")
    for ax in axes.ravel()[len(models):]:
        ax.set_axis_off()
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-1,1),cmap=cm),ax=axes.ravel().tolist(),
                 shrink=.68,label="Signed correlation")
    fig.suptitle(title,fontsize=11,wrap=True)
    fig.savefig(path,dpi=146)
    plt.close(fig)


def label(metric):
    return {"UU.global.soft.0.01":"Pure UU / c=.01","UU.global.soft.0.03":"Pure UU / c=.03"}.get(metric,metric)


def all_plots(run, selections, rows, heat):
    figures = run/"figures"
    figures.mkdir(exist_ok=True)
    for ix, (metric,frame) in enumerate(selections,1):
        prefix=f"{ix:02d}"
        title=label(metric)
        P = [r for r in rows if r["metric"]==metric and r["frame"]==frame and r["stage"]=="val_d" and r.get("MCC")]
        if not P:
            continue
        measure_names = sorted({r["measure"] for r in P})
        inside = {r["model"]: r for r in P if r["measure"]=="paired"}
        worst=min(inside,key=lambda m:float(inside[m]["margin_min"])) if inside else None
        fig, axes = plt.subplots(1,len(measure_names),figsize=(4.6*len(measure_names),3.6),
                                 sharey=True,squeeze=False,layout="constrained")
        for ax,m in zip(axes.ravel(),measure_names):
            q=[r for r in P if r["measure"]==m]
            for group,color in ((False,"#086788"),(True,"#ba4a38")):
                s=[r for r in q if r["model"].endswith("L")==group]
                ax.scatter([float(r["MCC"]) for r in s],[float(r["leak_max"]) for r in s],
                           color=color,label="L" if group else "Binary",s=25,alpha=.85)
                for r in s:
                    if r["practical"]!="True":
                        ax.annotate(r["model"],(float(r["MCC"]),float(r["leak_max"])),xytext=(2,2),
                                    textcoords="offset points",fontsize=6)
            ax.axvline(.8,c="#5e6e78",lw=.9,ls="--")
            ax.axhline(.4,c="#5e6e78",lw=.9,ls="--")
            ax.set(xlim=(min(.4,min(float(r["MCC"]) for r in P)-.025),1.01),ylim=(0,1.01),title=m.capitalize(),xlabel="MCC",ylabel="Maximum leakage")
            ax.legend(frameon=False,fontsize=8)
            mats={toy:heat[f"{toy}|{frame}|{m}|{metric}|val_d|matched_signed"]
                  for toy in PANEL if f"{toy}|{frame}|{m}|{metric}|val_d|matched_signed" in heat}
            chart_grid(figures/f"{prefix}_{m}_UT_panel.png",PANEL,mats,f"{title}\n{m} · {frame} · TEST")
            if m=="paired":
                chart_grid(figures/f"{prefix}_paired_UT_L.png",[toy for toy in PANEL if toy.endswith("L")],
                           mats,f"{title}\nPaired · {frame} · L models")
                if worst:
                    chart_grid(figures/f"{prefix}_paired_UT_worst.png",[worst],mats,
                               f"{title}\nPaired · {frame} · lowest margin")
        fig.suptitle(title,fontsize=9)
        fig.savefig(figures/f"{prefix}_MCC_leak.png",dpi=150)
        plt.close(fig)
        if len(measure_names)==2:
            fig,ax=plt.subplots(figsize=(6.6,4.3),layout="constrained")
            c={r["model"]:r for r in P if r["measure"]=="cartesian"}
            common=[toy for toy in PANEL if toy in inside and toy in c]
            x=np.array([float(c[toy]["margin_min"]) for toy in common])
            y=np.array([float(inside[toy]["margin_min"]) for toy in common])
            lo,hi=min(x.min(),y.min(),0.),max(x.max(),y.max(),0.)
            ax.plot([lo,hi],[lo,hi],color="#64717e",ls="--")
            ax.scatter(x,y,color=["#ba4a38" if t.endswith("L") else "#086788" for t in common],s=23)
            for toy,x0,y0 in zip(common,x,y):
                ax.annotate(toy,(x0,y0),xytext=(2,2),textcoords="offset points",fontsize=6)
            ax.set(title=title,xlabel="Cartesian minimum margin",ylabel="Paired minimum margin")
            fig.savefig(figures/f"{prefix}_paired_cartesian.png",dpi=150)
            plt.close(fig)


def pick(coverage, cfg):
    q = [r for r in coverage if r["measure"]=="paired" and r["stage"]=="val_d"]
    if cfg["wave"]=="POH01":
        from selection_poh import shortlist
        return shortlist(cfg["run"]) if q else []
    return [tuple(x) for x in cfg["candidates"]]


def publishable(run, z, cfg, selections):
    source = run/"results"
    dest = LAB/"reports"/run.name
    dest.mkdir(exist_ok=True,parents=True)
    names = ("fixed_coverage.csv","job_status.csv","evaluation_manifest.json","val_a_blind_rank.csv",
             "large_panel_stability.csv","lab14_locked_baseline.csv")
    for name in names:
        p=source/name
        if p.exists():
            (dest/name).write_bytes(p.read_bytes())
    rows=read_csv(source/"per_model_recovery.csv")
    write_csv(dest/"finalist_recovery.csv",[r for r in rows if (r["metric"],r["frame"]) in selections])
    write_json(dest/"archive.json",dict(file=z.name,sha256=sha(z),local_artifact=str(z)))
    write_json(dest/"plot_index.json",[
        dict(metric=m,frame=f,prefix=f"{i:02d}") for i,(m,f) in enumerate(selections,1)])


def report(run):
    lock = unseal(run)
    existing = run / "wave_summary.json"
    if existing.exists():
        summary = json_read(existing)
        z = run / "archive" / summary["archive"]
        verify_zip(z)
        if sha(z) != summary["digest"]:
            raise ValueError("Existing archive digest disagrees with summary")
        return
    cfg = json_read(run/"manifest/config.json")
    cfg["run"] = run
    src = run/"results"
    coverage = read_csv(src/"fixed_coverage.csv")
    rows = read_csv(src/"per_model_recovery.csv")
    selection = pick(coverage,cfg)
    with np.load(src/"all_recovery_correlations.npz",allow_pickle=False) as heat:
        all_plots(run,selection,rows,heat)
    write_csv(src/"fixed_finalists.csv",[dict(metric=m,frame=f) for m,f in selection])
    index = [dict(path=key,bytes=(run/key).stat().st_size,sha256=v)
             for key,v in lock.items() if key.startswith("jobs/")]
    write_csv(run/"results/locked_artifact_index.csv",index)
    members = [p for section in ("manifest","registry","locks","results","figures")
               for p in (run/section).rglob("*") if p.is_file()]
    members.extend(p for p in (run/"jobs").rglob("*") if p.suffix in (".json",".log"))
    z=archive(run,members)
    verify_zip(z)
    publishable(run,z,cfg,selection)
    write_json(run/"wave_summary.json",dict(run=run.name,archive=z.name,digest=sha(z),
               models=len(cfg["models"]),seed=cfg["seed"],fixed_candidates=selection))
    wave_index = run.parent/"wave_index.jsonl"
    lines = {r["run"]:r for r in (json_read(p) for p in run.parent.glob("*/wave_summary.json"))}
    import json
    wave_index.write_text("".join(json.dumps(r)+"\n" for _,r in sorted(lines.items())),encoding="utf-8")
    update_docs(run, z, cfg, coverage)
    print(run.name,"verified",z,flush=True)


def update_docs(run, z, cfg, coverage):
    for doc in ("README_RESULTS.md", "EXPERIMENT_LOG.md"):
        path = LAB / doc
        note = f"## {run.name}"
        current = path.read_text(encoding="utf-8") if path.exists() else f"# Lab 18-P {doc}\n"
        if note in current:
            continue
        if doc == "README_RESULTS.md":
            top = [r for r in coverage if r["measure"]=="paired" and r["stage"]=="val_d"]
            lines = []
            for panel in ("all","L"):
                r = next((r for r in top if r["panel"]==panel),None)
                if r:
                    lines.append(f"- {panel} 的最高固定配置为 `{r['metric']}`，{r['frame']} 坐标。"
                                 f"实用 {r['practical']}/{r['denominator']}，严格 {r['strict']}/{r['denominator']}。")
            body = "\n".join(lines) + f"\n\n[固定配置统计](reports/{run.name}/fixed_coverage.csv)"
        else:
            body = (f"{len(cfg['models'])} 个模型完成 seed {cfg['seed']} 的搜索与锁后 TEST 评价。"
                    f"ZIP 文件 `{z.name}` 的 SHA-256 为 `{sha(z)}`。")
        path.write_text(current.rstrip()+f"\n\n{note}\n\n{body}\n",encoding="utf-8")


if __name__=="__main__":
    report(Path(sys.argv[1]))
