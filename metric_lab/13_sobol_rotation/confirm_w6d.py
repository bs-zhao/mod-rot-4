"""W6D stage 3 summary: corrected vs uncorrected decoder on seeds 31/73/101 (evaluation only; run from this folder after `evaluate`)."""
import pandas as pd, numpy as np
R="../../outputs/metric_lab/13_sobol_rotation/"; k=["toy","metric","measure","variant"]
rd=lambda r,s:pd.read_csv(R+f"{r}/results/blind_i{s}_s{s}.csv").set_index(k)
S=(31,73,101); D={s:rd("W6D",s) for s in S}; C={31:rd("W6C",31),73:rd("W6D_ref",73),101:rd("W6D_ref",101)}
order=[l.split("|")[1].strip() for l in open("README_RESULTS.md",encoding="utf8").read().split("### 4.4")[1].split("\n") if l.startswith("| ") and "/" in l and "模型" not in l][:30]; assert len(order)==30
M=("T.DX.RWGL","T.DX.RWGL+curv*mixed","T.DX.RWGL+curv*self"); f=lambda X,m,h,c:pd.DataFrame({s:X[s].xs((m,h,"s9"),level=(1,2,3))[c] for s in S}).loc[order]
for m in M:
  for h in("h10","h05"):
    for n,X in(("dec",C),("cor",D)):
      p=f(X,m,h,"pass_lab05"); print(m,h,n,p.sum().tolist(),"all3",p.all(axis=1).sum(),"any",p.any(axis=1).sum(),"medMCC",f(X,m,h,"MCC").median().round(3).tolist())
for s in(73,101):
  a=rd("W6C",s); j=C[s][["MCC","pass_lab05"]].join(a[["MCC","pass_lab05"]],rsuffix="_C",how="inner"); print("repro vs W6C",s,len(j),(j.MCC-j.MCC_C).abs().max(),(j.pass_lab05!=j.pass_lab05_C).sum())
m="T.DX.RWGL";h="h10"; pc,pd_=f(C,m,h,"pass_lab05"),f(D,m,h,"pass_lab05"); tk=lambda r:" ".join("✓" if v else "✗" for v in r)
mc,lk,sup,mc0=f(D,m,h,"MCC"),f(D,m,h,"leak_max"),f(D,m,h,"supervised_MCC"),f(C,m,h,"MCC"); dl=f(D,m,h,"dL_vs_Rstar")
j=lambda r:" / ".join(f"{v:.3f}" for v in r)
L=[f"| {t} | {sup.loc[t,31]:.3f} | {j(mc.loc[t])} | {j(lk.loc[t])} | {tk(pc.loc[t])} | {tk(pd_.loc[t])} |" for t in order]; print("\n".join(L)); open("../../outputs/metric_lab/13_sobol_rotation/W6D/results/s3table.md","w",encoding="utf8").write("\n".join(L))
a3,d3=pc.all(axis=1),pd_.all(axis=1); print("all3 cor",[t for t in order if d3[t]]); print("gain",[t for t in order if d3[t]&~a3[t]],"lost",[t for t in order if a3[t]&~d3[t]])
anyp=pd_.any(axis=1); print("some",[t for t in order if anyp[t]&~d3[t]],"none",[t for t in order if not anyp[t]])
fl=~pd_.values; print("fails",fl.sum(),"loss<R*",(dl.values[fl]<0).sum()); dm=mc.mean(axis=1)-mc0.mean(axis=1); print("mean MCC diff",dm.round(3).to_dict(),dm.mean(),(dm>0).sum())
every=pd.concat([f(D,mm,hh,"pass_lab05") for mm in M for hh in("h05","h10")],axis=1).any(axis=1); print("never in any of 18 runs",[t for t in order if not every[t]])
