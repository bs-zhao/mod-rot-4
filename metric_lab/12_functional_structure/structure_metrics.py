"""Rotation-invariant sampling, signed-permutation-invariant structural objectives.
All energies are second moments, NOT squared mean derivatives. No T/model names.
A rank-r latent tensor has trailing k**r entries in row-major order. Its
moment has shape (number of fixed stimulus features, k**r, k**r).
"""
import itertools
from functools import lru_cache
import numpy as np

EPS = 1e-14

def moment(a):
    # a: observations x fixed channels x flattened latent tensor
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 3 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("invalid derivative samples")
    return np.einsum("nca,ncb->cab", a, a, optimize=True) / len(a)

RANK = {"G":1,"GM":1,"GC":1,"UX":1,"UU":2,"UU_IN":2,
        "UUU":3,"UUX":2,"UXX":1,"JX":1,"JXC":1,"JZ":1,"JZC":1,"GX":1,"GV":1}
def kronpower(R, r):
    A = R
    for _ in range(r-1):
        A = np.kron(A, R)
    return A

class Features:
    def __init__(self, blocks, R):
        self.blocks = blocks
        self.R = np.asarray(R, float)
        self.k = len(R)
        self.memo = {}
    def score(self, mid):
        key = ('score', mid)
        if key not in self.memo:
            self.memo[key] = REG[mid][0](self)
        return self.memo[key]
    def energy(self, name):
        key=("energy",name)
        if key not in self.memo:
            M = self.blocks[name]
            r = RANK[name]; A = kronpower(self.R, r)
            # M can contain conditional covariance matrices; no re-evaluation at R.
            V = np.einsum("ai,cij,aj->ca", A, M, A, optimize=True)
            scale = np.trace(M, axis1=-2, axis2=-1).sum()
            if np.min(V) < -1e-9 * max(abs(scale),1e-300):
                raise ValueError("non-PSD moment")
            self.memo[key] = np.maximum(V, 0).reshape((len(M),)+(self.k,)*r)
        return self.memo[key]
    def get(self, name):
        if name in self.memo: return self.memo[name]
        k = self.k
        if name in ("UX","UXX"):
            v = self.energy(name).T
        elif name in ("G","GM","GC","GX","GV"):
            v = self.energy(name).sum(0)
        elif name in ("UU","UU_IN","UUX"):
            v = self.energy(name).sum(0)
        elif name == "UUU":
            v = self.energy(name).sum(0)
        elif name.startswith("J"):
            base,mode=name.split(".")
            # Normalised residual off-diagonal energy of conditional gradient
            # second-moment matrices. Matrices computed on a common X panel.
            M = self.blocks[base]
            H = self.R @ M @ self.R.T
            d = np.diagonal(H,axis1=-2,axis2=-1)
            den = np.sum(H*H,axis=(1,2))
            active = den > EPS * max(den.max(),1e-300)
            if not active.any(): return 0.
            off = np.maximum(den - (d*d).sum(1),0)
            v = float(off[active].sum()/den[active].sum()) if mode=="weighted" else float(np.mean(off[active]/den[active]))
        else:
            raise KeyError(name)
        self.memo[name] = v
        return v

def norm(v):
    v=np.asarray(v,float); e=float(v.sum())
    return v/e if e>0 else np.zeros_like(v)
def soft(v,c=.03,n=None):
    v=np.asarray(v,float)
    return float(np.mean(v/(v+c/(v.size if n is None else n)))) if v.size else 0.
def scalar(v,kind,c):
    v=norm(v).ravel()
    if not v.any(): return 0.
    if kind=="soft": return soft(v,c)
    if kind=="lq": return float((v**c).sum()/len(v)**(1-c))
    if kind=="hoy":
        return float((v.sum()/np.linalg.norm(v)-1)/(np.sqrt(len(v))-1)) if len(v)>1 else 0.
    if kind=="entropy": return float(-np.sum(v*np.log(np.maximum(v,1e-300)))/np.log(len(v))) if len(v)>1 else 0.
    if kind=="tail": return float(1-v.max())
    raise KeyError(kind)
def grouped(B,axis,a,kind,c):
    B=np.asarray(B,float)
    if axis=="col": B=B.T
    r=B.sum(1); active=r>1e-15*max(r.sum(),1e-300)
    if not active.any(): return 0.
    vals=np.array([scalar(row,kind,c) for row in B[active]])
    w=r[active]**a
    return float(w@vals/w.sum())

def support_share(v,mask,kind,c):
    # Subset energy is normalised by the entire tensor, not by the subset.
    q=norm(v)
    s=q[mask]
    if kind=="share": return float(s.sum())
    if kind=="soft": return soft(s,c,n=q.size)
    if kind=="lq": return float((s**c).sum()/max(1,s.size)**(1-c))
    raise KeyError(kind)

# ids are part of the experimental protocol, no per-model branch.
REG={}
def register(mid, fn, blocks, family):
    if mid in REG: raise ValueError(mid)
    REG[mid]=(fn, tuple(blocks), family)

def build():
    recipes=[("soft",c) for c in (.003,.01,.03,.1,.3)]+[("lq",q) for q in (.1,.25,.5)]+[(s,0.) for s in ("hoy","entropy","tail")]
    for b in ("UX","UXX","G","GM","GC","GX","GV","UU","UUU","UUX"):
        for s,c in recipes:
            register(f"{b}.global.{s}.{c:g}",lambda F,b=b,s=s,c=c:scalar(F.get(b),s,c),[b],b)
    for b in ("UX","UXX"):
        for axis,a,(s,c) in itertools.product(("row","col"),(0.,.5,1.),recipes):
            register(f"{b}.{axis}.a{a:g}.{s}.{c:g}",lambda F,b=b,axis=axis,a=a,s=s,c=c:grouped(F.get(b),axis,a,s,c),[b],b)
    for b in ("UU","UUX","UUU"):
        r=RANK[b]
        for mode in ("self","mixed") if r==2 else ("self","mixed","all_distinct","two_distinct"):
            @lru_cache(maxsize=None)
            def mask(k,r=r,mode=mode):
                I=np.indices((k,)*r).reshape(r,-1).T
                n=np.array([len(set(row)) for row in I]).reshape((k,)*r)
                return {"self":n==1,"mixed":n>1,"all_distinct":n==r,"two_distinct":n==2}[mode]
            for s,c in [("share",0.)]+[("soft",c) for c in (.001,.01,.03,.1)]+[("lq",.25)]:
                register(f"{b}.{mode}.{s}.{c:g}",lambda F,b=b,m=mask,s=s,c=c:support_share(F.get(b),m(F.k),s,c),[b],mode)
    for b in ("JX","JXC","JZ","JZC"):
        for mode in ("weighted","equal"):
            name=b+"."+mode
            register(name,lambda F,name=name:F.get(name),[b],"joint_diag")
    # Conditional interaction signatures: a row is a latent axis; remaining
    # indices (incl. observed X for UUX) are distinct derivative channels.
    def tensor_rows(F,b):
        e=F.energy(b)
        return np.moveaxis(e,1,0).reshape(F.k,-1)
    for b in ("UU","UUX","UUU"):
        for a,(s,c) in itertools.product((0.,.5,1.),recipes):
            register(f"{b}.axisrow.a{a:g}.{s}.{c:g}",lambda F,b=b,a=a,s=s,c=c:grouped(tensor_rows(F,b),"row",a,s,c),[b],"tensor_axis")
    # Relative first/second/third directional signatures. Each column has
    # unit whole-block energy, so one near-zero derivative order is not
    # required to be nonzero. This is a developmental candidate, not an
    # assertion of universal sparsity.
    def profiles(F,order):
        g=norm(F.get("G"))
        h=np.diag(norm(F.get("UU")))
        cols=[g,h]
        if order==3:
            u=norm(F.get("UUU")); j=np.arange(F.k); cols.append(u[j,j,j])
        return np.column_stack(cols)
    for order,axis,a,(s,c) in itertools.product((2,3),("row","col"),(0.,.5,1.),(("soft",.03),("lq",.25),("hoy",0.))):
        register(f"PROFILE{order}.{axis}.a{a:g}.{s}.{c:g}",
                 lambda F,order=order,axis=axis,a=a,s=s,c=c:grouped(profiles(F,order),axis,a,s,c),
                 ["G","UU"]+(["UUU"] if order==3 else []),"profile")
    # Nonlinearity per axis relative to its first-order contribution.
    # Retain physical first/second derivative scales in a specified base
    # frame; divide by an invariant global reference to avoid zero division.
    def relative(F,delta):
        h=np.diag(F.get("UU")); g=F.get("G")
        return h/(h+g+delta*max(g.sum()+F.get("UU").sum(),1e-300))
    for delta in (.001,.01,.1):
        for kind in ("mean","soft"):
            register(f"RELSELF.{kind}.{delta:g}",lambda F,delta=delta,kind=kind:
                     float(np.mean(relative(F,delta))) if kind=="mean" else soft(relative(F,delta),.03),
                     ["G","UU"],"relative_self")
    # Functional channel separation: gradient covariance concentration and
    # contrast covariance, preserving all observed X, incl. fixed-bank boundaries.
    for b in ("G","GM","GC","GX","GV"):
        def offdiag(F,b=b):
            M=F.blocks[b].sum(0); Q=F.R@M@F.R.T
            den=(Q*Q).sum()
            return float(max(den-np.sum(np.diag(Q)**2),0)/den) if den>0 else 0.
        register(b+".offdiag",offdiag,[b],"joint_diag")
    # Historical locked controls, exact same active-row rule and M03 normalisation.
    def row(F):
        return grouped(F.get("UX"),"row",1.,"soft",.03)
    def glob(F):
        return scalar(F.get("UX"),"soft",.03)
    register("CTRL.E02",row,["UX"],"control")
    register("CTRL.RWGL",lambda F:.75*row(F)+.25*glob(F),["UX"],"control")
    # Fixed convex fusions: do NOT learn weights using model labels or T.
    core=("UX.row.a0.5.soft.0.03","UX.global.soft.0.03","UU.self.soft.0.01",
          "UU.mixed.soft.0.01","UU.global.soft.0.03","UUU.self.soft.0.01",
          "UUX.self.soft.0.01","UXX.global.soft.0.03","GM.global.soft.0.03",
          "GC.global.soft.0.03","JX.weighted","GC.offdiag")
    for a,b in itertools.combinations(core,2):
        for w in (.25,.5,.75):
            keys=(a,b); blocks=sorted(set(REG[a][1]+REG[b][1]))
            register(f"F.{w:g}[{a}+{b}]",lambda F,a=a,b=b,w=w:w*F.score(a)+(1-w)*F.score(b),blocks,"fusion")
    # Attenuate noisy UU when total curvature is weak relative to first-order
    # energy. The weight depends only on rotation-invariant block traces.
    # This avoids normalising a tiny learned UU block to unit importance.
    def adaptive(F,ux,uu,scale):
        h=F.get("UU").sum(); g=F.get("G").sum()
        w=h/(h+scale*g+1e-300)
        return (F.score(ux)+w*F.score(uu))/(1+w)
    for ux,uu,scale in itertools.product((core[0],core[1], "UX.col.a0.soft.0.03"),(core[2],core[3]),(.1,1.,10.)):
        register(f"ADAPT.{scale:g}[{ux}+{uu}]",lambda F,ux=ux,uu=uu,scale=scale:adaptive(F,ux,uu,scale),
                 ["UX","UU","G"],"adaptive_fusion")
    for keys in [
      (core[0],core[1],core[2]),(core[0],core[1],core[3]),
      (core[0],core[2],core[5]),(core[1],core[2],core[6]),
      (core[0],core[2],core[10]),(core[1],core[8],core[9]),
      (core[0],core[2],core[8],core[9]),(core[0],core[2],core[5],core[6]),
      (core[0],core[1],core[2],core[3],core[10])]:
        blocks=sorted(set(sum((REG[x][1] for x in keys),())))
        register("F.equal["+"+".join(keys)+"]",lambda F,keys=keys:float(np.mean([F.score(x) for x in keys])),blocks,"fusion")
build()

def values(blocks,R,ids=None):
    F=Features(blocks,R)
    return {i:F.score(i) if all(b in blocks for b in REG[i][1]) else np.nan for i in (REG if ids is None else ids)}

def objective(blocks,mid):
    if not all(b in blocks for b in REG[mid][1]): return lambda R:np.nan
    return lambda R:Features(blocks,R).score(mid)
