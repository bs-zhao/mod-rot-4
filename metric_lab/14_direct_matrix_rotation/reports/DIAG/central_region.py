# dev: response derivatives only at the central fraction q of TRAIN subjects (Mahalanobis radius). argv: subset-run name (DMG03 | DMR01_x), out csv, worker, nworkers
import sys; sys.path.insert(0,"."); from directrot.io import *; import run as RUN, pandas as pd; from directrot import metrics,tensor,search,moments,polynomial as po,latent_distribution as ld; from directrot.eval_only.recovery import Eval
name,dst,w,nw=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); cfg=RUN.WAVES[name]; out=paths()[1]; reg=metrics.frozen_registry(); reg["FC+0.1ZI"]=((lambda F,f=metrics.adaptive_registry()["FC[UX.RWGL|UU.GL.S0.03]"][0]:f(F)+.1*(F["ZH"]+F["ZS"]).sum(-1)),reg[metrics.FROZEN[1]][1]); rec=[]
for t in PANEL[w::nw]:
    ev=Eval(out,t); bl=Blind(out/f"frozen_inputs/blind/{t}.npz")
    if cfg.get("subset"): bl.train=RUN.subset(bl.train,cfg["subset"])
    xb,F=RUN.features_for(out,t,bl,31); c,s=bl.frame("s9_2"); V=(bl.Z[bl.train]-c)/s; V=V-V.mean(0); tr=po.Trials(bl,xb,po.halves_of(bl,31),bl.train); sc=np.sqrt(V.var(0).mean()); W=V/sc
    C,A,_=po.fit(tr,W,3,1e-4,0); rad=np.einsum("ij,jk,ik->i",W,np.linalg.inv(np.cov(W.T)),W); o=np.argsort(rad); Z=ld.state(V,31)[0]; k=bl.k
    for q in (1.,.5,.25,.1,.02):
        an=np.sort(o[:max(int(q*len(o)),50)]); an=an if len(an)<=4096 else np.sort(np.random.default_rng([31,51]).choice(an,4096,replace=False)); S=moments.assemble(xb,*[[moments.derivs(W[an],A,C,d)] for d in (1,2,3)]); u=np.abs(S["l2"]).sum(); S["curv"]=np.array(u/(u+abs(np.trace(S["JT"])))); S.update(Z)
        B=metrics.Bound(reg,lambda R,need=None:tensor.features(S,R,need),float(S["curv"]),search.haar(k,200,4),S); g=search.run(B,k,31,"P")
        for i,m in enumerate(g["ids"]): e=ev.score("s9_2",g["R"][i,0])[0]; rec.append(dict(run=name,toy=t,q=q,metric=str(m),passed=e["passed"],MCC=e["MCC"],leak=e["leak_max"]))
    pd.DataFrame(rec).to_csv(dst+f"_{w}.csv",index=False); print(t,flush=True)
