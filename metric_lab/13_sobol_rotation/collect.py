"""Post-hoc figures and key bundle (evaluation only; reads locked blind results).
usage: collect.py --run-id W6A [--config METRIC MEASURE VARIANT]"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sobolrot.common import *                       # noqa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ut_grid(out, cfg, fname, title):
    import pandas as pd
    d = pd.read_csv(out / "results" / "blind_recovery.csv")
    mats = np.load(out / "results" / "recovery_correlations.npz")
    metric, measure, variant = cfg
    sub = d[(d.metric == metric) & (d.measure == measure) & (d.variant == variant)].set_index("toy")
    fig, axs = plt.subplots(5, 6, figsize=(24, 21))
    from scipy.optimize import linear_sum_assignment
    for ax, toy in zip(axs.ravel(), MODELS):
        rid = f"{toy}|{measure}|{variant}|{metric}"
        if rid not in mats.files:
            ax.text(.5, .5, f"{toy}\nno rotation ({sub.status.get(toy, 'NA')})", ha="center", va="center"); ax.axis("off"); continue
        S = mats[rid]; A = np.abs(S); r, c = linear_sum_assignment(-A); M = S[:, c]
        ax.imshow(np.abs(M), vmin=0, vmax=1, cmap="viridis")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7, color="w" if abs(M[i, j]) < .6 else "k")
        rw = sub.loc[toy]
        ax.set_title(f"{toy} {'PASS' if rw.pass_lab05 else 'fail'}\nMCC {rw.MCC:.3f} (sup {rw.supervised_MCC:.3f}) leak {rw.leak_max:.2f}", fontsize=9,
                     color="green" if rw.pass_lab05 else "red")
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"U{j+1}" for j in c], fontsize=7)
        ax.set_yticks(range(M.shape[0])); ax.set_yticklabels([f"T{i+1}" for i in range(M.shape[0])], fontsize=7)
    fig.suptitle(title + f"\n{metric} | {measure} | {variant}   rows T, columns matched U, signed r", fontsize=13)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / fname, dpi=80, bbox_inches="tight"); plt.close(fig)
    print("wrote", out / "figures" / fname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="W6A")
    ap.add_argument("--config", nargs=3)
    a = ap.parse_args(); out = OUTROOT / a.run_id
    import pandas as pd
    cov = pd.read_csv(out / "results" / "fixed_coverage.csv")
    cfgs = [tuple(a.config)] if a.config else [tuple(r) for r in cov[["metric", "measure", "variant"]].head(3).values]
    for i, cfg in enumerate(cfgs):
        ut_grid(out, cfg, f"UT_all30_top{i+1}.png", f"Lab13 {a.run_id} fixed config #{i+1} (post-hoc ranking)")


if __name__ == "__main__":
    main()
