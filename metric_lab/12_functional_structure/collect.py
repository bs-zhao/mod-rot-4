"""Post-lock summary figures and compact result archive.
No truth data are opened here: only the already evaluated result tables/UT matrices.
"""
import argparse,json,zipfile
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from io_adapter import ROOT,MODELS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="W5pilot"); p.add_argument("--include-curves",action="store_true")
    a=p.parse_args()
    from pathlib import Path
    if Path(a.run_id).name!=a.run_id or a.run_id in (".",".."): p.error("invalid run-id")
    out=ROOT/"outputs/metric_lab/12_functional_structure"/a.run_id
    res=out/"results"; d=pd.read_csv(res/"blind_recovery.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Representative heatmap nearest median MCC, not the best single seed.
    with np.load(res/"recovery_correlations.npz",allow_pickle=False) as cs:
        for toy,g in d.groupby("toy"):
            h=g.dropna(subset=["MCC"])
            ranks=h.groupby(["metric","variant"],as_index=False).agg(
                mcc=("MCC","median"),leak=("leak_max","median"),passes=("pass_lab05","sum"),n=("pass_lab05","size"))
            ranks=ranks.sort_values(["mcc","leak"],ascending=[False,True]).drop_duplicates("metric").head(3)
            if not len(ranks):continue
            fig,axes=plt.subplots(1,len(ranks),figsize=(4.8*len(ranks),4.4),squeeze=False)
            for ax,(_,r) in zip(axes[0],ranks.iterrows()):
                z=h[(h.metric==r.metric)&(h.variant==r.variant)].copy()
                rr=z.iloc[np.argmin(np.abs(z.MCC-r.mcc))]
                C=np.abs(cs[rr.row_id]); i,j=linear_sum_assignment(-C); C=C[:,j]
                im=ax.imshow(C,vmin=0,vmax=1,cmap="viridis")
                k=len(C)
                for ii in range(k):
                    for jj in range(k):
                        ax.text(jj,ii,f"{C[ii,jj]:.3f}",ha="center",va="center",color="black" if C[ii,jj]>.6 else "white")
                ax.set_xticks(range(k),[f"U{x+1}" for x in range(k)])
                ax.set_yticks(range(k),[f"T{x+1}" for x in range(k)])
                ax.set_title(f"{r.metric}\n{r.variant}; MCC {rr.MCC:.3f}; leak {rr.leak_max:.3f}\n{r.passes}/{r.n} passed",fontsize=8,wrap=True)
            fig.suptitle(toy+" — top three distinct metrics (post-hoc development readout)")
            fig.tight_layout(); fig.savefig(res/f"UT_top3_{toy}.png",dpi=160);plt.close(fig)
    # Export diagnostics without copying large derivative cache arrays.
    meta=[]
    for f in sorted((out/"cache").glob("*/*/*.npz")):
        with np.load(f,allow_pickle=False) as z:
            m=json.loads(str(z["meta"])); meta.append(dict(file=f.relative_to(out).as_posix(),**m))
    (res/"cache_diagnostics.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    files=list(res.glob("*"))+list((out/"manifest").glob("*.json"))+list((out/"screen").glob("*/*.csv"))+list((out/"oracle_screen").glob("*/*.csv"))
    if (out/"shortlist.json").exists(): files.append(out/"shortlist.json")
    if a.include_curves:files+=list((out/"screen").glob("*/*.npz"))+list((out/"oracle_screen").glob("*/*.npz"))
    target=out.parent/(a.run_id+"_key.zip")
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(set(files)):
            if f.is_file():z.write(f,(Path(a.run_id)/f.relative_to(out)).as_posix())
    print(target)

if __name__=="__main__":main()
