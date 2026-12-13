# three-seed robustness table: rob.py <run> <outdir>
import pandas as pd,sys,os; O="D:/Projects/rotation/mod-rot-4-lab14/outputs/metric_lab/14_direct_matrix_rotation/"; r0,od=sys.argv[1:3]; os.makedirs(od,exist_ok=True); pd.set_option("display.width",220); K=["spec","frame","metric"]
D=pd.concat([pd.read_csv(O+r+"/results/blind_recovery.csv").assign(seed=s) for s,r in ((31,r0),(73,r0+"_s73"),(101,r0+"_s101"))])
assert (D.groupby(K+["toy"]).size()==3).all(), "incomplete"
p=D.pivot_table(index=K,columns="seed",values="passed",aggfunc="sum"); p.columns=[f"seed{c}" for c in p.columns]; g=D.groupby(K+["toy"]).passed; a=g.min(); p["all_seeds"]=a.groupby(K).sum(); p["any_seed"]=g.max().groupby(K).sum(); p=p.sort_values(["all_seeds","any_seed"],ascending=False).reset_index(); p.to_csv(od+"/seed_robustness.csv",index=False)
print(len(p),"configs; all_seeds counts",p.all_seeds.value_counts().sort_index().tail(6).to_dict()); print(p.groupby(["spec","frame"]).all_seeds.agg(["max","mean"]).round(2).to_string())
for n,q in (("ALL",p),("RESP",p[~p.metric.str.contains("ZI|ZT")])):
    print(n); print(q.head(8).to_string()); b=q.iloc[0]; x=a.loc[b.spec,b.frame,b.metric]; y=g.sum().loc[b.spec,b.frame,b.metric]; print("  not robust (passes of 3):",{t:int(y[t]) for t in x.index[~x.astype(bool)]})
m=a.groupby("toy").sum(); print("configs robust per toy:",m.sort_values().to_dict()); print("robust union",int((m>0).sum()))
b=p.iloc[0]; q=D[(D.spec==b.spec)&(D.frame==b.frame)&(D.metric==b.metric)]; s=f"最稳配置 `{b.metric}` / `{b.spec}` / {b.frame}：\n\n| 模型 | 监督上限 | 种子31 MCC/泄漏 | 种子73 | 种子101 | 三次全过 |\n|---|---:|---|---|---|:-:|\n"
for t in q.toy.drop_duplicates(): z=q[q.toy==t].set_index("seed"); s+=f"| {t} | {z.supervised_MCC[31]:.3f} | "+" | ".join(f"{z.MCC[i]:.3f}/{z.leak_max[i]:.2f}{'✓' if z.passed[i] else '✗'}" for i in (31,73,101))+f" | {'✓' if z.passed.all() else '✗'} |\n"
open(od+"/table.md","w",encoding="utf-8").write(s)
