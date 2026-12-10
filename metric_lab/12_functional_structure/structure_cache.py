"""Derivative/contrast cache, shared by analytic and learned surfaces.
Uses Cartesian panels of latent points and observed complete X rows. On fixed
banks, the entire bank is used for pure latent derivatives and contrasts,
and the common interior subset for derivatives w.r.t. X. No X perturbations.
"""
import numpy as np
import torch
from structure_metrics import moment

def panel(pl, latent, seed, n_latent=128, n_x=32, law="empirical"):
    rng=np.random.default_rng([seed,12,1])
    ids=np.asarray(pl.splits["train"],int)
    if law=="empirical":
        V=latent[rng.choice(ids,min(n_latent,len(ids)),replace=False)]
    elif law=="gaussian":
        V=latent[ids].mean(0)+rng.normal(size=(n_latent,latent.shape[1]))*latent[ids].std(0)
    else: raise ValueError(law)
    if pl.fixed_bank is not None:
        X=np.asarray(pl.fixed_bank,float)
    else:
        rng=np.random.default_rng([seed,12,2])
        # Random TRAIN subjects and one complete row each: no synthetic X.
        s=rng.choice(ids,n_x,replace=True)
        ix=pl.starts[s]+np.array([rng.integers(pl.counts[i]) for i in s])
        X=pl.x[ix]
    mask=np.ones(len(X),bool)
    if pl.fixed_bank is not None and pl.x_domain is not None:
        # Legacy fixed bank consists of amount/probability pairs with six cols.
        # x_domain metadata is a declared physical support; do not mask random X.
        if X.shape[1]!=6: raise ValueError("unrecognised bank support")
        mask=(X[:,[0,1,3,4]]>0).all(1)&((X[:,[2,5]]>0)&(X[:,[2,5]]<1)).all(1)
    if not mask.any(): raise ValueError("no interior stimulus rows")
    return V,(X-pl.x_mean)/pl.x_std,mask,X

def derivatives(f, V, X, mask, order=3, chunk=64, device="cpu"):
    """V and X are already in the chosen base frame.
    Chunk AD; do not even compute X derivatives at invalid bank endpoints.
    Full third derivatives are computed only on interior points, while pure
    latent third derivatives are computed on all rows, including endpoints.
    """
    k,p=V.shape[1],X.shape[1]; n,m=len(V),len(X)
    W=np.column_stack([np.repeat(V,m,axis=0),np.tile(X,(n,1))])
    inside=np.tile(mask,n)
    out={}
    def collect(fn, W0):
        arr=[]
        for i in range(0,len(W0),chunk):
            t=torch.as_tensor(W0[i:i+chunk],dtype=torch.float64,device=device)
            a=torch.func.vmap(fn)(t).detach().cpu().numpy()
            if not np.isfinite(a).all(): raise FloatingPointError("nonfinite derivatives; no zero imputation")
            arr.append(a)
        return np.concatenate(arr)
    def g_lat(w): return torch.func.grad(lambda v:f(torch.cat([v,w[k:]])))(w[:k])
    def h_lat(w): return torch.func.hessian(lambda v:f(torch.cat([v,w[k:]])))(w[:k])
    def t_lat(w): return torch.func.jacfwd(torch.func.hessian(lambda v:f(torch.cat([v,w[k:]]))))(w[:k])
    G=collect(g_lat,W).reshape(n,m,k)
    H=collect(h_lat,W)
    # Stimulus-conditional gradient covariance and stimulus difference.
    out["G"]=moment(G.reshape(-1,1,k))
    mean=G.mean(1); out["GM"]=moment(mean[:,None,:])
    out["GC"]=moment((G-mean[:,None,:]).reshape(-1,1,k))
    by_x=G.mean(0); centered_v=G-by_x[None,:,:]
    centered_x=G-mean[:,None,:]
    out["GX"]=moment(by_x[:,None,:])
    out["GV"]=moment(centered_v.reshape(-1,1,k))
    out["JX"]=np.einsum("nmi,nmj->mij",G,G,optimize=True)/n
    out["JXC"]=np.einsum("nmi,nmj->mij",centered_v,centered_v,optimize=True)/n
    out["JZ"]=np.einsum("nmi,nmj->nij",G,G,optimize=True)/m
    out["JZC"]=np.einsum("nmi,nmj->nij",centered_x,centered_x,optimize=True)/m
    out["UU"]=moment(H.reshape(-1,1,k*k))
    out["UU_IN"]=moment(H[inside].reshape(-1,1,k*k))
    full=collect(torch.func.hessian(f),W[inside])
    out["UX"]=moment(full[:,:k,k:].transpose(0,2,1))
    # Equality of total block trace and mean square; record concentration in tail
    # to flag fragile finite-panel estimates (especially power functions).
    def diag(a):
        s=(a.reshape(len(a),-1)**2).sum(1)
        j=max(1,int(np.ceil(.01*len(s))))
        return float(np.sort(s)[-j:].sum()/s.sum()) if s.sum()>0 else 0.
    meta=dict(n_latent=n,n_x=m,n_interior=int(mask.sum()),n_points=n*m,
              n_interior_points=int(inside.sum()),ux_top1_share=diag(full[:,:k,k:]),
              uu_top1_share=diag(H),g_top1_share=diag(G.reshape(-1,k)))
    if order==3:
        T=collect(t_lat,W)
        out["UUU"]=moment(T.reshape(-1,1,k**3))
        # third-order mixed derivatives with one/two stimulus axes
        tf=collect(torch.func.jacfwd(torch.func.hessian(f)),W[inside])
        out["UUX"]=moment(tf[:,:k,:k,k:].transpose(0,3,1,2).reshape(-1,p,k*k))
        out["UXX"]=moment(tf[:,:k,k:,k:].transpose(0,2,3,1).reshape(-1,p*p,k))
        meta.update(uuu_top1_share=diag(T),uux_top1_share=diag(tf[:,:k,:k,k:]),
                    uxx_top1_share=diag(tf[:,:k,k:,k:]))
    return out,meta

def frame_moments(blocks, scale):
    """If raw = centre + diag(scale)*V, apply chain rule for latent axes.
    Identical raw panel for raw/std variants, no recomputed rotated law."""
    ans={}
    from structure_metrics import RANK
    for b,M in blocks.items():
        s=np.asarray(scale,float); a=s
        for _ in range(RANK[b]-1): a=np.kron(a,s)
        ans[b]=M*a[None,:,None]*a[None,None,:]
    return ans
