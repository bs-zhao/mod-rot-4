"""Heatmaps of |corr(parameter, rotated Z axis)| on TEST for the final, response-only configuration (no Z-independence term), first resampling run (keep0).  Also prints the per-model table.   python make_figure.py <lab14 worktree>"""
import re; from score_practical import *; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.colors import LinearSegmentedColormap
M = "FC[UX.RWGL|UU.GL.S0.03]"; txt = (H.parent / "00_project_flow/06_beta_registry_README.md").read_text(encoding="utf-8"); names = {}
for l in txt.split("## 明细")[0].splitlines():
    c = [x.strip() for x in l.split("|")]
    if len(c) > 5 and c[1] in PANEL: names[c[1]] = re.findall(r"([A-Za-z_0-9]+)=", c[4])
cm = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"]); g = d[d.metric == M].groupby("toy"); n = g.rough.sum(); med = g[["MCC", "MCC_min", "leak"]].median()
fig, ax = plt.subplots(5, 6, figsize=(15, 13.4), facecolor="#fcfcfb"); print("| 模型 | 对应相关，平均 | 对应相关，最低 | 最大非对应相关 | 7 次中恢复几次 |\n|---|---:|---:|---:|---:|")
for a, t in zip(ax.reshape(-1), PANEL):
    e = Eval(O, t); f, = (O / "DMR01_keep0/blind" / t).glob("*.npz"); z = np.load(f); R = z["R"][list(z["ids"]).index(M), 0]; q = matched(e.T, e.V["s9_2"] @ R.T); A = np.abs(q["C"])[:, q["perm"]]; k = len(A); im = a.imshow(A, cmap=cm, vmin=0, vmax=1)
    for i in range(k):
        for j in range(k): a.text(j, i, f"{A[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=9 if k < 6 else 7, color="white" if A[i, j] > .55 else "#0b0b0b")
    a.set_xticks(range(k), [f"U{j + 1}" for j in range(k)], fontsize=8); a.set_yticks(range(k), names[t] if len(names[t]) == k else [f"T{i + 1}" for i in range(k)], fontsize=8); a.tick_params(length=0, colors="#52514e"); [s.set_visible(False) for s in a.spines.values()]
    a.set_xticks(np.arange(k - 1) + .5, minor=True); a.set_yticks(np.arange(k - 1) + .5, minor=True); a.grid(which="minor", color="#fcfcfb", lw=2); a.tick_params(which="minor", length=0); a.set_title(f"{t}   recovered {n[t]}/7", fontsize=11, color="#0b0b0b", weight="normal" if n[t] == 7 else "bold")
    print(f"| {t} | {med.MCC[t]:.2f} | {med.MCC_min[t]:.2f} | {med.leak[t]:.2f} | {n[t]}/7 |")
fig.suptitle("|Correlation| between true parameters (rows) and blindly recovered axes (columns), TEST subjects\nBold title = not recovered in all 7 resampling runs; matrices show the first run", fontsize=13, color="#0b0b0b"); fig.tight_layout(rect=(0, 0, .93, .95)); c = fig.colorbar(im, cax=fig.add_axes((.945, .3, .012, .4))); c.outline.set_visible(False); c.set_label("|r|"); fig.savefig(H / "recovered_correlations.png", dpi=110, facecolor=fig.get_facecolor())
