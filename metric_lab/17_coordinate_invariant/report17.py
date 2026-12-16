"""Summarize completed Lab 17 diagnostic and replication runs."""
from collections import defaultdict
from pathlib import Path

from common17 import LAB, OUT, csv_save, historical_metrics, json_save, np, records, sha, summarize_archive
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FRAMES = ("s9", "s9_2")
KEYS = ("identity", "orthogonal", "uniform", "axial_scale", "determinant_one_mixing",
        "affine", "axial_nonlinear", "cross_nonlinear", "cubic_full", "decoder_polar")
LABELS = ("True T", "Orthogonal", "Uniform scale", "Axis scales", "SPD mixing", "Full affine",
          "Axis nonlinear", "Cross-axis nonlinear", "Full cubic", "Frozen Decoder")


def summarize_affine(root):
    ids = historical_metrics()
    rows = records(OUT / "CI_A/coverage.csv")
    first = records(OUT / "CI_A/first_flip.csv")
    by = {(r["frame"], r["metric"], r["condition"]): r for r in rows}
    ranking, paths = [], []
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2), layout="constrained",
                             gridspec_kw={"width_ratios": (1.6, 1)})
    for j, frame in enumerate(FRAMES):
        h = np.array([[int(by[frame,m,c]["haar"]) for c in KEYS] for m in ids])
        im = axes[j,0].imshow(h, vmin=0, vmax=30, aspect="auto", cmap="Blues")
        axes[j,0].set(xticks=range(len(KEYS)), yticks=range(len(ids)), title=frame+"  |  Distortion arms")
        axes[j,0].set_xticklabels(LABELS, rotation=32, ha="right",fontsize=8)
        axes[j,0].set_yticklabels(["Adaptive UX col","Adaptive UX global","Fusion .50","Fusion .75",
                                   "Pooled Lq .10","Pooled Lq .25","Soft L0 .01","Soft L0 .03"],fontsize=8)
        for i in range(h.shape[0]):
            for l in range(h.shape[1]):
                axes[j,0].text(l,i,str(h[i,l]),ha="center",va="center",fontsize=8,color="white" if h[i,l]>17 else "#163052")
        ts = np.linspace(0,1,21)
        curves = np.asarray([[int(by[frame,m,f"path_{t:.2f}"]["haar"]) for t in ts] for m in ids])
        local = np.asarray([[int(by[frame,m,f"path_{t:.2f}"]["any"]) for t in ts] for m in ids])
        sub = [r for r in first if r["frame"]==frame and r["metric"] in ids and r["first_grid_t"]]
        first_time = np.asarray([float(r["first_grid_t"]) for r in sub])
        axes[j,1].fill_between(ts, curves.min(0), curves.max(0),color="#96b4d0",alpha=.38,label="Haar range")
        axes[j,1].plot(ts,np.median(curves,axis=0),color="#175486",lw=2,label="Haar median")
        axes[j,1].plot(ts,np.median(local,axis=0),color="#a45f30",lw=1.7,linestyle="--",label="Haar and plane median")
        axes[j,1].set(xlabel="Polar path t",ylabel="Models with a lower-loss probe",ylim=(0,30.5),
                     xlim=(0,1),title=frame+"  |  Affine deformation path")
        axes[j,1].legend(loc="upper left",fontsize=8,frameon=False)
        paths.append(dict(frame=frame,model_metric_pairs=240,first_switch_count=len(sub),
                    first_switch_min=float(first_time.min()),first_switch_median=float(np.median(first_time)),
                    regained_reference=sum(r["recovered_after_first"]=="True" for r in sub)))
        for ix,c in enumerate(KEYS):
            exact = [int(by[frame,m,c]["any"]) for m in ids]
            ranking.append(dict(frame=frame,condition=c,haar_min=int(h[:,ix].min()),
                                haar_max=int(h[:,ix].max()),full_probe_min=min(exact),full_probe_max=max(exact)))
    fig.suptitle("When the eight historical Oracle objectives change direction",fontsize=15,weight="semibold")
    fig.savefig(root/"affine_distortion.png",dpi=180)
    plt.close(fig)
    csv_save(root/"affine_condition_summary.csv",ranking)
    csv_save(root/"affine_path_summary.csv",paths)


def recoveries(run):
    reports = records(OUT / run / "recovery.csv")
    return {(r["frame"],r["config"],r["mode"]): [(z["model"],z["passed"]=="True")
        for z in reports if (z["frame"],z["config"],z["mode"])==(r["frame"],r["config"],r["mode"])] for r in reports}


def summarize_robustness(root):
    names = {
        "behavior": ("CI_B_E","CI_G_B_73","CI_G_B_101"),
        "distribution": ("CI_C","CI_G_C_73","CI_G_C_101"),
        "consensus": ("CI_D","CI_G_D_73","CI_G_D_101"),
    }
    counts, per_model = [], []
    for target, runs in names.items():
        tables = [recoveries(r) for r in runs]
        methods = set.intersection(*(set(t) for t in tables))
        for f, c, d in sorted(methods):
            items = [{m: passed for m, passed in t[f,c,d]} for t in tables]
            positives = [set(k for k,v in t.items() if v) for t in items]
            sus = set.intersection(*positives)
            union = set.union(*positives)
            counts.append(dict(track=target,frame=f,config=c,mode=d,
                              seed_31=len(positives[0]),seed_73=len(positives[1]),seed_101=len(positives[2]),
                              intersection=len(sus),union=len(union),denominator=30))
            for model in sorted(items[0]):
                per_model.append(dict(track=target,frame=f,config=c,mode=d,model=model,
                                  seed31=items[0][model],seed73=items[1][model],seed101=items[2][model]))
    csv_save(root/"three_seed_coverage.csv",counts)
    csv_save(root/"three_seed_models.csv",per_model)
    return counts


def main():
    root=OUT/"CI_SYNTHESIS"
    root.mkdir(exist_ok=False)
    summarize_affine(root)
    summarize_robustness(root)
    sources=[r for r in OUT.iterdir() if r.is_dir() and (r/"manifest.json").exists()]
    json_save(root/"manifest.json",dict(inputs={r.name:sha(r/"manifest.json") for r in sources},
                                      registered_old_targets=historical_metrics()))
    summarize_archive(root.name,list(root.iterdir()),
            [root/"affine_condition_summary.csv",root/"affine_path_summary.csv",root/"three_seed_coverage.csv"])


if __name__ == "__main__":
    main()
