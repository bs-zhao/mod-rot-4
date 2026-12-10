"""Evaluation of both new and unchanged historical metric libraries.
The legacy UU block is restricted to the same interior panel as UX.
The new pure latent metrics use the full stimulus panel.
"""
import numpy as np
from structure_metrics import REG, Features
from wave4_2 import metrics as legacy

IDS = list(REG)+legacy.ALL_IDS
CONTROLS = {"L06|"+x for x in legacy.L06_CONTROLS}

class Registry:
    def __init__(self, blocks):
        self.blocks=blocks
        A,B=self.legacy_blocks(np.eye(blocks["G"].shape[-1]))
        self.zero=legacy.zero_flags(A,B)[0]
        vals={key:[] for key in legacy.L03["_comp"]}
        for Q in legacy.haar(len(A)):
            A,B=self.legacy_blocks(Q)
            for key,fn in legacy.L03["_comp"].items():
                vals[key].append(fn(B,A))
        self.st=dict(null={key:(float(np.median(v)),float(np.std(v))+1e-12) for key,v in vals.items()})
    def legacy_blocks(self,R,F=None):
        F=F if F is not None else Features(self.blocks,R)
        return F.get("UU_IN"),F.get("UX")
    def many(self,R):
        F=Features(self.blocks,R)
        A,B=self.legacy_blocks(R,F)
        new=[F.score(i) if all(b in self.blocks for b in REG[i][1]) else np.nan for i in REG]
        return np.r_[new,legacy.evaluate_all(A,B,self.st,self.zero)]
    def objective(self,mid):
        if mid in REG:
            if not all(b in self.blocks for b in REG[mid][1]): return lambda R:np.nan
            return lambda R:Features(self.blocks,R).score(mid)
        def f(R):
            A,B=self.legacy_blocks(R)
            return legacy.evaluate_ids(A,B,self.st,self.zero,[mid])[0]
        return f

def family(mid):
    if mid in REG: return REG[mid][2]
    return mid.split("|")[0]+":"+mid.split("|")[1].split(".")[0]
