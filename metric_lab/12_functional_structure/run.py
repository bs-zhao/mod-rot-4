"""Lab 12 experiment runner. Run from repository root; all writes under new OUT.
Stages: prepare -> oracle-cache / infer-cache -> screen -> shortlist ->
oracle-search / blind -> lock -> evaluate -> report.
No model/NP retraining; no edits to historical outputs. New model IDs may be
added to the panel only via an explicitly new protocol.
"""
import argparse, itertools, json, sys, os, time
from pathlib import Path
from io_adapter import *
from structure_cache import panel, derivatives
from registry import Registry, IDS, CONTROLS, family
from wave2.optimizers import givens, haar, d_sp

def atomic_csv(path,df):
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix(".tmp.csv")
    df.to_csv(t,index=False); t.replace(path)

def blind_guard():
    """Additional runtime firewall. Selection may be a development shortlist,
    but numerical search must never read any reference or Oracle array."""
    def audit(event,args):
        if event!="open" or not args or not isinstance(args[0],(str,bytes,os.PathLike)): return
        s=os.fsdecode(args[0]).replace("\\","/").lower()
        if any(x in s for x in ("/eval_only/","/s8_supervised_rotation/","/s8_2_supervised_rotation/",
              "/s9_rotation","/s9_2_rotation","/models/generate/","/cache/o/","/oracle_search/","/oracle_screen/","/screen/")):
            raise PermissionError("truth firewall: "+s)
    sys.addaudithook(audit)

def prepare_all(out,models):
    for toy in models:
        m=prepare(out,toy); f=out/"manifest"/(toy+".json")
        if f.exists() and json.loads(f.read_text())!=m: raise ValueError("input manifest changed; use new run-id")
        write_json(f,m)
        print("prepared",toy,m["k"],m["p"],flush=True)

def cache(out,toy,arm,seed,args):
    import torch
    from wave4_2.surfaces import DecoderSurface
    from structure_metrics import RANK
    file=cache_path(out,toy,arm,seed)
    pl=load_pl(out,toy); mf=out/"manifest"/(toy+".json")
    if not mf.is_file(): raise RuntimeError("run prepare first")
    source=json.loads(mf.read_text())
    # Freeze data and checkpoints (cache reuse is only legal if settings agree).
    if sha256(path_for(out,toy))!=source["payload_sha256"]: raise ValueError("payload changed")
    if sha256(Path(pl.checkpoint_file))!=source["hashes"]["checkpoint"]: raise ValueError("checkpoint changed")
    settings=dict(code=code_digest(),toy=toy,arm=arm,seed=seed,order=args.order,n_latent=args.n_latent,
                  n_x=args.n_x,law=("empirical" if arm=="O" else args.law),
                  bank_mask=args.bank_mask,clip_quantile=args.clip_quantile,
                  device=args.device,payload_sha256=source["payload_sha256"],checkpoint=source["hashes"]["checkpoint"])
    if arm=="O":
        settings["eval_sha256"]=source["eval_sha256"]
        if sha256(path_for(out,toy,True))!=source["eval_sha256"]: raise ValueError("eval payload changed")
    if file.is_file():
        with np.load(file,allow_pickle=False) as a: meta=json.loads(str(a["meta"]))
        if meta["settings"]!=settings: raise ValueError("cache settings changed: use new run-id")
        print("reuse",file,flush=True);return
    if arm=="O":
        from oracle_surface import oracle
        ev=load_ev(out,toy); T=ev["T"]
        tr=pl.splits["train"]; tm=T[tr].mean(0); ts=T[tr].std(0)
        if np.any(ts<=0): raise ValueError("constant T")
        latent=(T-tm)/ts
        V,X,mask,xraw=panel(pl,latent,seed,args.n_latent,args.n_x,"empirical",args.bank_mask)
        fn=oracle(toy,pl,tm,ts,T[tr[:4]],xraw[:16])
    else:
        surf=DecoderSurface(pl); surf.net.to(args.device)
        V,X,mask,xraw=panel(pl,pl.z,seed,args.n_latent,args.n_x,args.law,args.bank_mask)
        fn=surf.eta()
    t=time.time()
    blocks,diag=derivatives(fn,V,X,mask,order=args.order,chunk=args.chunk,device=args.device,clip_quantile=args.clip_quantile)
    diag.update(block_trace={b:float(np.trace(v,axis1=-2,axis2=-1).sum()) for b,v in blocks.items()})
    settings_meta=dict(settings=settings,code=settings["code"],diagnostics=diag,seconds=time.time()-t)
    write_npz(file,**blocks,z_scale=pl.z.std(0),meta=np.array(json.dumps(settings_meta,allow_nan=False)))
    print("cached",toy,arm,seed,diag["n_points"],"seconds",round(time.time()-t,1),flush=True)

def sweep(k):
    # Historical subset sweep: same angle applied to every unordered pair
    # within each subset, in fixed lexicographic order. All 0/90 are signed perms.
    Q=[]; group=[]; angle=[]
    for n in range(2,k+1):
        for ix in itertools.combinations(range(k),n):
            for a in range(0,91,15):
                R=np.eye(k)
                for i,j in itertools.combinations(ix,2):
                    R=givens(k,i,j,np.deg2rad(a))@R
                Q.append(R);group.append("-".join(map(str,ix)));angle.append(a)
    return np.array(Q),np.array(group),np.array(angle)

def curve_flags(y):
    # y: groups x 7, strict ties: ALL tied minimisers must be permitted.
    ok=np.isfinite(y).all(1); tol=1e-9*np.maximum(1.,np.max(np.abs(np.where(np.isfinite(y),y,0)),axis=1))
    flat=(np.ptp(y,axis=1)<=tol)|~ok
    minimum=np.min(y,axis=1); tied=y<=minimum[:,None]+tol[:,None]
    p=ok&~flat&~tied[:,1:6].any(1)
    m=ok&~flat&~tied[:,2:5].any(1)
    # Weak marginal is reported only as diagnostic: at least one near-axis
    # minimum, not a replacement for strict criterion.
    weak=ok&~flat&tied[:,[0,1,5,6]].any(1)
    return dict(perfect=bool(p.all()),marginal=bool(m.all()),frac=float(m.mean()),
                weak_frac=float(weak.mean()),flat_frac=float(flat.mean()),valid=bool(ok.all()))

def oracle_screen(out,toy,seed,args):
    import pandas as pd
    b,_=load_cache(out,toy,"O",seed,"s9")
    k=b["G"].shape[-1]; Q,grp,ang=sweep(k)
    P=haar(k,args.probes,np.random.default_rng([seed,12,81,k]))
    rotations=np.concatenate([Q,P]); reg=Registry(b)
    file=out/"oracle_screen"/toy/f"i{seed}.npz"
    sh=sha256(cache_path(out,toy,"O",seed))
    if file.exists():
        with np.load(file,allow_pickle=False) as a:
            if str(a["cache_hash"])!=sh or not np.array_equal(a["Q"],rotations):
                raise ValueError("Oracle screen settings changed; new run-id")
            return a["O"],a["Q"],a["group"],a["angle"]
    O=np.array([reg.many(q) for q in rotations]); n=len(Q)
    rows=[]
    for j,mid in enumerate(IDS):
        y=O[:n,j]; flag=curve_flags(y.reshape(-1,7))
        better=float(np.mean(O[n:,j]<y[0]-1e-9*max(1.,abs(y[0])))) if np.isfinite(O[:,j]).all() else np.nan
        rows.append(dict(toy=toy,seed=seed,metric=mid,family=family(mid),**flag,probe_better=better))
    atomic_csv(file.with_suffix(".csv"),pd.DataFrame(rows))
    write_npz(file,metrics=np.array(IDS),Q=rotations,group=grp,angle=ang,O=O,cache_hash=np.array(sh))
    print("oracle screen",toy,seed,flush=True)
    return O,rotations,grp,ang

def oracle_rank(out,models,seeds):
    import pandas as pd
    d=pd.concat([pd.read_csv(out/"oracle_screen"/t/f"i{s}.csv") for t in models for s in seeds],ignore_index=True)
    a=d[~d.metric.isin(CONTROLS)].groupby(["metric","family"],as_index=False).agg(
        perfect=("perfect","sum"),marginal=("marginal","sum"),mean_frac=("frac","mean"),
        probe_better=("probe_better","mean"),valid=("valid","sum"))
    a["n"]=len(models)*len(seeds)
    a=a.sort_values(["marginal","mean_frac","probe_better"],ascending=[False,False,True])
    atomic_csv(out/"results"/"oracle_rank.csv",a)
    print(a.head(30).to_string(index=False),flush=True)

def screen(out,toy,seed,args):
    import pandas as pd
    from scipy.stats import spearmanr
    ev=load_ev(out,toy); k=ev["T"].shape[1]
    O,rotations,grp,ang=oracle_screen(out,toy,seed,args)
    Q=rotations[:len(grp)]
    for variant in VARIANTS:
        ib,im=load_cache(out,toy,"I",seed,variant); IR=Registry(ib)
        star=ev[variant+"|R_star"]
        I=np.array([IR.many(q@star) for q in rotations])
        rows=[]; l=len(Q)
        for j,mid in enumerate(IDS):
            o,i=O[:l,j],I[:l,j]; fo=curve_flags(o.reshape(-1,7)); fi=curve_flags(i.reshape(-1,7))
            pear=spear=np.nan
            if np.isfinite(o).all() and np.isfinite(i).all() and np.std(o)>1e-12 and np.std(i)>1e-12:
                pear=float(np.corrcoef(o,i)[0,1]); spear=float(spearmanr(o,i).statistic)
            def probes(a):
                if not np.isfinite(a).all(): return np.nan
                return float(np.mean(a[l:]<a[0]-1e-9*max(1.,abs(a[0]))))
            rows.append(dict(toy=toy,variant=variant,seed=seed,metric=mid,family=family(mid),
                 **{"O_"+a:b for a,b in fo.items()},**{"I_"+a:b for a,b in fi.items()},
                 both_marginal=fo["marginal"] and fi["marginal"],pearson=pear,spearman=spear,
                 O_probe_better=probes(O[:,j]),I_probe_better=probes(I[:,j])))
        atomic_csv(out/"screen"/toy/f"{variant}_i{seed}.csv",pd.DataFrame(rows))
        write_npz(out/"screen"/toy/f"{variant}_i{seed}_curves.npz",
                  metrics=np.array(IDS),Q=rotations,group=grp,angle=ang,O=O,I=I)
        print("screen",toy,variant,seed,flush=True)

def shortlist(out,models,seeds,top):
    import pandas as pd
    files=[out/"screen"/t/f"{v}_i{s}.csv" for t in models for v in VARIANTS for s in seeds]
    if not all(p.is_file() for p in files):
        raise FileNotFoundError("complete the requested entire panel before shortlist")
    d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    if len(d)!=len(models)*len(seeds)*len(VARIANTS)*len(IDS):
        raise ValueError("incomplete or duplicated screen")
    d=d[~d.metric.isin(CONTROLS)]
    # Fixed variant, all models and seeds. No per-model method selection.
    s=d.groupby(["metric","variant","family"],as_index=False).agg(
        O=("O_marginal","sum"),I=("I_marginal","sum"),both=("both_marginal","sum"),
        Ofrac=("O_frac","mean"),Ifrac=("I_frac","mean"),pearson=("pearson","median"),
        Oprobe=("O_probe_better","mean"),Iprobe=("I_probe_better","mean"),
        Ovalid=("O_valid","sum"),Ivalid=("I_valid","sum"))
    s["n"]=len(models)*len(seeds)
    atomic_csv(out/"results"/"screen_rank.csv",s)
    # Keep three distinct lanes; Oracle success is not a mandatory filter.
    ids={}
    def add(rows,lane):
        for _,r in rows.iterrows():
            ids.setdefault((r.metric,r.variant),[]).append(lane)
    for lane,cols,asc in [
          ("oracle",["O","Ofrac","Oprobe"],[False,False,True]),
          ("joint",["both","I","O","Ifrac"],[False,False,False,False]),
          ("inferred",["I","Ifrac","Iprobe"],[False,False,True])]:
        good=s[(s.Ovalid==s.n) if lane=="oracle" else ((s.Ivalid==s.n)&((s.Ovalid==s.n) if lane=="joint" else True))]
        ordered=good.sort_values(cols+["metric","variant"],ascending=asc+[True,True])
        add(ordered.head(top),lane)
    # Protect novel families from being crowded out by hundreds of near-duplicates.
    good=s[(s.Ivalid==s.n)&(s.Ovalid==s.n)]
    add(good.sort_values(["both","Ifrac","Ofrac","metric"],ascending=[False,False,False,True]).groupby("family").head(1),"family_champion")
    for mid in ("CTRL.E02","CTRL.RWGL","L03|Fz.A+B+C","L03|SL0.UXUU.e0.01","L03|UX.lq.1","L06|B08.M03.c0.03"):
        for v in VARIANTS: ids.setdefault((mid,v),[]).append("historical_control")
    outj=dict(code=code_digest(),models=list(models),screen_seeds=list(seeds),
              rule="development selection across the entire panel; no truth used in later numerical search",
              candidates=[dict(metric=m,variant=v,lanes=l) for (m,v),l in ids.items()])
    write_json(out/"shortlist.json",outj)
    print("shortlist",len(ids),"fixed metric x frame configurations",flush=True)

def chosen(out,args):
    if args.metric:
        return [(m,v) for m in args.metric for v in VARIANTS]
    f=out/"shortlist.json" if not args.shortlist_from else out.parent/args.shortlist_from/"shortlist.json"
    d=json.loads(f.read_text())
    if d["code"]!=code_digest(): raise ValueError("shortlist code mismatch")
    if not set(args.model).issubset(d["models"]): raise ValueError("search model not in shortlist panel")
    return [(x["metric"],x["variant"]) for x in d["candidates"]]

def solve_stage(out,toy,arm,iseed,sseed,args,candidates):
    from search import solve
    root=out/("oracle_search" if arm=="O" else "blind")
    path=root/toy/f"i{iseed}_s{sseed}_{args.budget}.npz"
    settings=dict(code=code_digest(),toy=toy,arm=arm,iseed=iseed,sseed=sseed,budget=args.budget,
                  cache_sha256=sha256(cache_path(out,toy,arm,iseed)),
                  candidates=[list(x) for x in candidates])
    if path.is_file():
        with np.load(path,allow_pickle=False) as a: old=json.loads(str(a["settings"]))
        if old!=settings: raise ValueError("existing job settings differ; new run-id needed")
        print("reuse",path,flush=True);return
    arrays={}; rows=[]
    for v in VARIANTS:
        block,_=load_cache(out,toy,arm,iseed,v); reg=Registry(block); k=block["G"].shape[-1]
        for j,(mid,variant) in enumerate(candidates):
            if variant!=v: continue
            L=reg.objective(mid); z=solve(L,k,sseed,args.budget)
            tag=f"r{j:04d}"; valid=z["R"] is not None
            if valid: arrays[tag+"|R"]=z["R"]
            if z["finalists"]:
                arrays[tag+"|finalists"]=np.stack([f["Q"] for f in z["finalists"]])
                arrays[tag+"|final_loss"]=np.array([f["f"] for f in z["finalists"]])
            def fin(x): return float(x) if np.isfinite(x) else None
            rows.append(dict(tag=tag,metric=mid,variant=v,status=z["status"],loss=fin(z["f"]),spread=fin(z["spread"]),n_evals=z["n_evals"]))
            print(arm,toy,iseed,sseed,mid,v,z["status"],flush=True)
    write_npz(path,**arrays,settings=np.array(json.dumps(settings)),rows=np.array(json.dumps(rows,allow_nan=False)))

def lock(out,models,seeds,sseeds,budget):
    files=[out/"blind"/t/f"i{i}_s{s}_{budget}.npz" for t in models for i in seeds for s in sseeds]
    if not all(f.is_file() for f in files): raise FileNotFoundError("all requested blind jobs must exist before lock")
    first=None; caches={}
    for f in files:
        with np.load(f,allow_pickle=False) as a:
            st=json.loads(str(a["settings"])); rows=json.loads(str(a["rows"]))
            if st["code"]!=code_digest() or st["arm"]!="I" or st["budget"]!=budget: raise ValueError("wrong blind job")
            if first is None: first=st["candidates"]
            if first!=st["candidates"]: raise ValueError("candidate registry differs across jobs")
            if sorted((r["metric"],r["variant"]) for r in rows)!=sorted(map(tuple,first)): raise ValueError("incomplete search job")
            cp=cache_path(out,st["toy"],"I",st["iseed"]); sh=sha256(cp)
            if sh!=st["cache_sha256"]: raise ValueError("inferred cache changed")
            caches[cp.relative_to(out).as_posix()]=sh
    manifest=dict(code=code_digest(),models=list(models),iseeds=list(seeds),sseeds=list(sseeds),budget=budget,
                  candidates=first,caches=caches,
                  files=[dict(file=f.relative_to(out).as_posix(),sha256=sha256(f)) for f in files])
    path=out/"results"/"blind_lock.json"
    if path.exists() and json.loads(path.read_text())!=manifest: raise ValueError("existing lock differs; use new run-id")
    write_json(path,manifest)
    print("locked",len(files),flush=True)

def evaluate(out):
    import pandas as pd
    from wave2.evaluate_recovery import matched
    from wave2.optimizers import rel_dist
    path=out/"results"/"blind_lock.json"; m=json.loads(path.read_text())
    if m["code"]!=code_digest(): raise ValueError("code differs")
    for r in m["files"]:
        if sha256(out/r["file"])!=r["sha256"]: raise ValueError("blind result changed")
    for p,h in m["caches"].items():
        if sha256(out/p)!=h: raise ValueError("locked inferred cache changed")
    rows=[]; mats={}; rots={}; ora=[]
    for toy in m["models"]:
        src=json.loads((out/"manifest"/(toy+".json")).read_text())
        if sha256(path_for(out,toy))!=src["payload_sha256"] or sha256(path_for(out,toy,True))!=src["eval_sha256"]:
            raise ValueError("frozen evaluation data changed")
        pl=load_pl(out,toy); ev=load_ev(out,toy); te=ev["test"]; T=ev["T"][te]
        tr=pl.splits["train"]; tm=ev["T"][tr].mean(0); ts=ev["T"][tr].std(0)
        for v in VARIANTS:
            center,scale=frame(pl,v); V=(pl.z[te]-center)/scale
            star=ev[v+"|R_star"]; sup=matched(T,V@star.T)
            # fixed T evaluation threshold, report stricter common threshold too
            for i,s in itertools.product(m["iseeds"],m["sseeds"]):
                f=out/"blind"/toy/f"i{i}_s{s}_{m['budget']}.npz"
                ib,_=load_cache(out,toy,"I",i,v); ir=Registry(ib)
                with np.load(f,allow_pickle=False) as a:
                    for d in json.loads(str(a["rows"])):
                        if d["variant"]!=v:continue
                        mid=d["metric"]; tag=d["tag"]; rid=f"{toy}|{v}|{i}|{s}|{mid}"
                        row=dict(toy=toy,variant=v,iseed=i,sseed=s,metric=mid,status=d["status"],row_id=rid,
                                 L_hat=d["loss"],supervised_MCC=sup["MCC"],supervised_leak=sup["leak_max"],
                                 pass_lab05=False,pass_leak20=False,pass_leak30=False)
                        if tag+"|R" in a.files:
                            R=a[tag+"|R"]; r=matched(T,V@R.T); gap=sup["MCC"]-r["MCC"]; Lstar=ir.objective(mid)(star)
                            row.update(MCC=r["MCC"],MCC_min=r["min"],leak_max=r["leak_max"],leak_mean=r["leak_mean"],
                                MCC_gap=gap,dist_to_Rstar=rel_dist(R,star),L_Rstar=Lstar,dL_vs_Rstar=d["loss"]-Lstar,
                                pass_lab05=gap<=.05 and r["leak_max"]<threshold(toy),
                                pass_leak20=gap<=.05 and r["leak_max"]<.2,pass_leak30=gap<=.05 and r["leak_max"]<.3)
                            row["failure_type"]="pass" if row["pass_lab05"] else ("lower objective at bad solution" if d["loss"]<Lstar-1e-9 else "ambiguous or search")
                            mats[rid]=r["signed"]; rots[rid]=R
                        rows.append(row)
                f=out/"oracle_search"/toy/f"i{i}_s{s}_{m['budget']}.npz"
                if not f.exists(): continue
                ob,_=load_cache(out,toy,"O",i,v); Or=Registry(ob)
                with np.load(f,allow_pickle=False) as a:
                    for d in json.loads(str(a["rows"])):
                        if d["variant"]!=v:continue
                        mid=d["metric"]; tag=d["tag"]
                        r=dict(toy=toy,variant=v,iseed=i,sseed=s,metric=mid,status=d["status"],practical=False)
                        if tag+"|R" in a.files:
                            Q=a[tag+"|R"]; ideal=matched(T,((T-tm)/ts)@Q.T)
                            trans=matched(T,V@star.T@Q.T)
                            r.update(d_sp=d_sp(Q),L_hat=d["loss"],L_identity=Or.objective(mid)(np.eye(len(Q))),
                                     ideal_MCC=ideal["MCC"],ideal_leak=ideal["leak_max"],transfer_MCC=trans["MCC"],
                                     transfer_leak=trans["leak_max"],practical=ideal["MCC"]>=.95 and ideal["leak_max"]<.2 and
                                     sup["MCC"]-trans["MCC"]<=.05 and trans["leak_max"]<threshold(toy))
                        ora.append(r)
        print("evaluated",toy,flush=True)
    atomic_csv(out/"results"/"blind_recovery.csv",pd.DataFrame(rows))
    atomic_csv(out/"results"/"oracle_recovery.csv",pd.DataFrame(ora))
    write_npz(out/"results"/"recovery_correlations.npz",**mats)
    write_npz(out/"results"/"found_rotations.npz",**rots)

def report(out):
    import pandas as pd
    d=pd.read_csv(out/"results"/"blind_recovery.csv")
    s=d.groupby(["metric","variant","toy"],as_index=False).agg(
       n=("pass_lab05","size"),passes=("pass_lab05","sum"),MCC=("MCC","median"),leak=("leak_max","median"))
    s["all_pass"]=s.n==s.passes
    atomic_csv(out/"results"/"toy_coverage.csv",s)
    a=s.groupby(["metric","variant"],as_index=False).agg(toys=("toy","nunique"),passed=("all_pass","sum"),
       median_MCC=("MCC","median"),worst_leak=("leak","max"))
    a=a.sort_values(["passed","median_MCC"],ascending=False)
    o=out/"results"/"oracle_recovery.csv"
    if o.exists() and o.stat().st_size>2:
        od=pd.read_csv(o)
        osum=od.groupby(["metric","variant","toy"],as_index=False).agg(n=("practical","size"),passes=("practical","sum"))
        osum["all_pass"]=osum.n==osum.passes
        atomic_csv(out/"results"/"oracle_coverage.csv",osum)
    atomic_csv(out/"results"/"coverage.csv",a)
    print(a.head(30).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("prepare","oracle-cache","oracle-screen","oracle-rank","infer-cache","screen","shortlist","oracle-search","blind","lock","evaluate","report"))
    ap.add_argument("--run-id",default="W5pilot")
    ap.add_argument("--model",nargs="+",choices=MODELS,default=list(MODELS))
    ap.add_argument("--seeds",type=int,nargs="+",default=[31])
    ap.add_argument("--search-seeds",type=int,nargs="+",default=[31])
    ap.add_argument("--order",type=int,choices=(2,3),default=3)
    ap.add_argument("--n-latent",type=int,default=64)
    ap.add_argument("--n-x",type=int,default=32)
    ap.add_argument("--law",choices=("empirical","gaussian"),default="empirical")
    ap.add_argument("--bank-mask",choices=("all","col"),default="all")
    ap.add_argument("--clip-quantile",type=float,default=1.)
    ap.add_argument("--chunk",type=int,default=32)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--probes",type=int,default=128)
    ap.add_argument("--top",type=int,default=12)
    ap.add_argument("--metric",nargs="+",choices=IDS)
    ap.add_argument("--shortlist-from",help="prior run-id containing frozen development shortlist")
    ap.add_argument("--budget",choices=("P","S0","S1"),default="P")
    a=ap.parse_args()
    if not a.run_id or Path(a.run_id).name!=a.run_id or a.run_id in (".",".."): ap.error("run-id must be a simple directory name")
    if a.shortlist_from and (Path(a.shortlist_from).name!=a.shortlist_from or a.shortlist_from in (".","..")): ap.error("invalid shortlist run-id")
    if not 0<a.clip_quantile<=1: ap.error("clip quantile in (0,1]")
    if a.bank_mask=="col" and a.order==3: ap.error("MASK-COL requires --order 2")
    if min(a.n_latent,a.n_x,a.chunk,a.probes,a.top)<1: ap.error("positive sample sizes required")
    out=ROOT/"outputs/metric_lab/12_functional_structure"/a.run_id
    if a.stage=="prepare": prepare_all(out,a.model)
    elif a.stage in ("oracle-cache","infer-cache"):
        arm="O" if a.stage=="oracle-cache" else "I"
        if arm=="I":blind_guard()
        for toy,i in itertools.product(a.model,a.seeds):cache(out,toy,arm,i,a)
    elif a.stage=="oracle-screen":
        for toy,i in itertools.product(a.model,a.seeds):oracle_screen(out,toy,i,a)
    elif a.stage=="oracle-rank":oracle_rank(out,a.model,a.seeds)
    elif a.stage=="screen":
        for toy,i in itertools.product(a.model,a.seeds):screen(out,toy,i,a)
    elif a.stage=="shortlist":shortlist(out,a.model,a.seeds,a.top)
    elif a.stage in ("oracle-search","blind"):
        candidates=chosen(out,a)
        if a.stage=="blind":blind_guard()
        for toy,i,s in itertools.product(a.model,a.seeds,a.search_seeds):
            solve_stage(out,toy,"O" if a.stage=="oracle-search" else "I",i,s,a,candidates)
    elif a.stage=="lock":lock(out,a.model,a.seeds,a.search_seeds,a.budget)
    elif a.stage=="evaluate":evaluate(out)
    else:report(out)
if __name__=="__main__":main()
