"""Parallel launcher, Windows/SLURM compatible; calls the separate Lab 12 stages.
All subprocess outputs and logs live in the new run directory. Fails closed;
never advances past a failed stage. Re-run the same command to reuse caches.
"""
import argparse, os, sys, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from io_adapter import ROOT, LAB, MODELS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("oracle","screen","search","all","validate"),default="all")
    p.add_argument("--run-id",default="W5pilot")
    p.add_argument("--model",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--device",default="cpu")
    p.add_argument("--order",type=int,choices=(2,3),default=3)
    p.add_argument("--n-latent",type=int,default=64)
    p.add_argument("--n-x",type=int,default=32)
    p.add_argument("--chunk",type=int,default=32)
    p.add_argument("--law",choices=("empirical","gaussian"),default="empirical")
    p.add_argument("--bank-mask",choices=("all","col"),default="all")
    p.add_argument("--clip-quantile",type=float,default=1.)
    p.add_argument("--seeds",nargs="+",type=int,default=[31])
    p.add_argument("--search-seeds",nargs="+",type=int,default=[31])
    p.add_argument("--budget",choices=("P","S0","S1"),default="P")
    p.add_argument("--top",type=int,default=12)
    p.add_argument("--probes",type=int,default=128)
    p.add_argument("--shortlist-from")
    p.add_argument("--metric",nargs="+")
    a=p.parse_args()
    if a.jobs<1:p.error("jobs must be positive")
    if a.phase=="validate" and not (a.shortlist_from or a.metric):p.error("validate requires a frozen shortlist or explicit metrics")
    if Path(a.run_id).name!=a.run_id or a.run_id in (".",".."):p.error("invalid run-id")
    logs=ROOT/"outputs/metric_lab/12_functional_structure"/a.run_id/"logs"; logs.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",KMP_DUPLICATE_LIB_OK="TRUE")
    common=["--run-id",a.run_id,"--order",str(a.order),"--n-latent",str(a.n_latent),"--n-x",str(a.n_x),
            "--chunk",str(a.chunk),"--law",a.law,"--bank-mask",a.bank_mask,"--clip-quantile",str(a.clip_quantile),
            "--device",a.device,"--budget",a.budget,"--top",str(a.top),"--probes",str(a.probes),
            "--seeds",*map(str,a.seeds),"--search-seeds",*map(str,a.search_seeds)]
    if a.shortlist_from:common+=["--shortlist-from",a.shortlist_from]
    if a.metric:common+=["--metric",*a.metric]
    def step(stage,models):
        key=stage+"_"+(models[0] if len(models)==1 else "panel")
        cmd=[sys.executable,str(LAB/"run.py"),stage,*common,"--model",*models]
        start=time.time()
        with (logs/(key+".log")).open("a",encoding="utf-8") as f:
            f.write("\nCOMMAND "+repr(cmd)+"\n");f.flush()
            code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
            f.write(f"\nexit={code}; seconds={time.time()-start:.1f}\n")
        print(key,"exit",code,"seconds",round(time.time()-start,1),flush=True)
        return code
    def serial(s):
        if step(s,a.model):raise SystemExit(s+" failed: see logs")
    def parallel(s):
        jobs=1 if a.device!="cpu" and s.endswith("cache") else a.jobs
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            code=list(ex.map(lambda t:step(s,[t]),a.model))
        if any(code):raise SystemExit(s+" failed: "+str([t for t,c in zip(a.model,code) if c]))
    if a.phase in ("oracle","screen","all","validate"):
        serial("prepare");parallel("oracle-cache")
        if a.phase!="validate":
            parallel("oracle-screen");serial("oracle-rank")
        if a.phase=="oracle":return
        parallel("infer-cache")
        if a.phase!="validate":
            parallel("screen");serial("shortlist")
        if a.phase=="screen":return
    parallel("oracle-search");parallel("blind");serial("lock");serial("evaluate");serial("report")

if __name__=="__main__":main()
