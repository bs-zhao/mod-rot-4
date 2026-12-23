# dev: scale-free fusion of response loss and ZI on stored states (no re-estimation). argv: run
import sys; from pathlib import Path; sys.path.insert(0,"."); from directrot.io import *; import pandas as pd; from directrot import metrics,tensor,search; from directrot.eval_only.recovery import Eval
run=sys.argv[1]; out=paths()[1]; A=metrics.adaptive_registry(); f,d=A["FC[UX.RWGL|UU.GL.S0.03]"]; zi=lambda F:(F["ZH"]+F["ZS"]).sum(-1); u=A["FC[UX.RWGL|UU.GL.S0.03]+1rho*UN.GL.S0.03+0.3ZI"]; rec=[]
for t in PANEL:
    ev=Eval(out,t); k=ev.Rstar["s9_2"].shape[0]; a=load_npz(next((out/run/"blind"/t).glob("s9_2__trial__glm3__*.npz"))); S={q[2:]:v for q,v in a.items() if q.startswith("S_")}; feat=lambda R,need=None:tensor.features(S,R,need)
    P=metrics.Bound({"r":(f,d),"z":(zi,("ZH","ZS"))},feat,float(S["curv"]),search.haar(k,200,4),S); H=search.haar(k,4000,8); FH=P.F(H); vr,vz=P.eval("r",FH),P.eval("z",FH); q=search.run(P,k,31,"P"); mr,mz=float(q["f"][0].min()),float(q["f"][1].min()); sr,sz=np.median(vr)-mr,np.median(vz)-mz
    R={"r":(f,d),"z":(zi,("ZH","ZS"))}; dd=d+("ZH","ZS")
    for w in (.1,.3,1): R[f"range+{w}"]=((lambda F,w=w:(f(F)-mr)/sr+w*(zi(F)-mz)/sz),dd)
    R["max"]=((lambda F:np.maximum((f(F)-mr)/sr,(zi(F)-mz)/sz)),dd)
    for e in (.03,.1,.3): R[f"nash{e}"]=((lambda F,e=e:np.log((f(F)-mr)/sr+e)+np.log((zi(F)-mz)/sz+e)),dd)
    R["raw0.3"]=((lambda F:f(F)+.3*zi(F)),dd)
    B=metrics.Bound(R,feat,float(S["curv"]),search.haar(k,200,4),S); g=search.run(B,k,31,"P")
    for i,m in enumerate(g["ids"]): s=ev.score("s9_2",g["R"][i,0])[0]; rec.append(dict(toy=t,metric=str(m),passed=s["passed"],MCC=s["MCC"],sr=sr,sz=sz))
d_=pd.DataFrame(rec); print(d_.groupby("metric").passed.sum().to_string()); x=d_.pivot(index="toy",columns="metric",values="passed").astype(int); x["sr"]=d_.groupby("toy").sr.first().round(3); x["sz"]=d_.groupby("toy").sz.first().round(3); print(x.to_string())
