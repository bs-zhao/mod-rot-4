"""Truth-free optimisation. Input only cached inferred moments and metric IDs."""
import numpy as np
from scipy.optimize import minimize_scalar
from wave2.optimizers import search, d_sp, givens, BUDGET, haar
BUDGET["P"]={2:(128,3),3:(128,3),4:(128,3),6:(512,5)}

def solve(L,k,seed,budget="P"):
    rng=np.random.default_rng([seed,12,77,k])
    Qs=haar(k,64,rng)
    vals=np.array([L(q) for q in Qs])
    finite=np.isfinite(vals)
    if not finite.all():
        return dict(status="undefined",R=None,f=np.nan,finalists=[],n_evals=len(vals),spread=np.nan)
    spread=float(np.quantile(vals,.95)-vals.min())
    tol=1e-10*max(1.,np.max(np.abs(vals)))
    if np.ptp(vals)<=tol:
        return dict(status="flat",R=None,f=np.nan,finalists=[],n_evals=len(vals),spread=spread)
    if k==2:
        # All registered losses are invariant to signed permutations: every
        # O(2) element is equivalent to an SO(2) angle in a 90 degree sector.
        n=901 if budget=="P" else 3601
        a=np.linspace(0,np.pi/2,n)
        q=lambda x:givens(2,0,1,x)
        v=np.array([L(q(x)) for x in a])
        if not np.isfinite(v).all():
            return dict(status="undefined grid",R=None,f=np.nan,finalists=[],n_evals=n+64,spread=spread)
        mins=np.where((v[1:-1]<=v[:-2])&(v[1:-1]<=v[2:]))[0]+1
        starts=np.r_[0,n-1,mins]
        order=starts[np.argsort(v[starts])[:12]]
        fin=[]
        for i in order:
            z=minimize_scalar(lambda t:L(q(t)),bounds=(a[max(0,i-1)],a[min(n-1,i+1)]),
                              method="bounded",options={"xatol":1e-12})
            t=float(z.x) if z.fun<v[i] else float(a[i])
            fin.append(dict(Q=q(t),f=float(L(q(t)))))
        best=min(fin,key=lambda x:x["f"])
        return dict(status="ok",R=best["Q"],f=best["f"],finalists=fin,
                    n_evals=n+64,spread=spread)
    z=search(L,k,seed,budget=budget)
    return dict(status=z["status"],R=z["R"],f=z["f"],finalists=z["finalists"],
                n_evals=z.get("n_evals",len(vals)),spread=spread)

def search_jobs(blocks,ids,seed,budget):
    from registry import Registry
    reg=Registry(blocks); k=blocks["G"].shape[-1]
    for mid in ids:
        yield mid,solve(reg.objective(mid),k,seed,budget)
