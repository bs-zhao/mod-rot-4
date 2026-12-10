"""Synthetic tests: no data, checkpoints or truth-bearing files required.
Run from root: python metric_lab/12_functional_structure/test_structure.py
"""
import unittest
import numpy as np
from io_adapter import *
from structure_metrics import REG,RANK,Features,moment,values,objective,kronpower
from structure_cache import derivatives,frame_moments
from registry import Registry, IDS
from wave2.optimizers import givens,haar

class StructureTest(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
    def test_registry(self):
        self.assertEqual(len(REG),671)
        self.assertEqual(len(IDS),1086)
        self.assertEqual(len(IDS),len(set(IDS)))
    def test_contraction(self):
        for r in (1,2,3):
            k=4; R=haar(k,1,self.rng)[0]; A=kronpower(R,r)
            x=self.rng.normal(size=(19,3,k**r)); M=moment(x)
            e=np.einsum("ai,cij,aj->ca",A,M,A,optimize=True)
            actual=np.einsum("ai,nci->nca",A,x)
            np.testing.assert_allclose(e,(actual**2).mean(0),atol=2e-12)
    def test_scale_and_trace(self):
        k=3; s=np.array([.7,1.,2.])
        for b,r in RANK.items():
            a=self.rng.normal(size=(17,2,k**r)); m=moment(a)
            scale=s
            for _ in range(r-1):scale=np.kron(scale,s)
            got=frame_moments({b:m},s)[b]
            np.testing.assert_allclose(got,moment(a*scale[None,None,:]),atol=1e-12)
            R=haar(k,1,self.rng)[0]
            F=Features({b:got},R)
            np.testing.assert_allclose(F.energy(b).sum(),np.trace(got,axis1=-2,axis2=-1).sum())
    def test_A3(self):
        V=self.rng.uniform(.1,.9,(9,2)); X=self.rng.uniform(.1,.9,(7,2))
        f=lambda w:w[0]*w[2]+w[0]*w[1]*w[3]
        blocks,meta=derivatives(f,V,X,np.ones(len(X),bool),order=3,chunk=32)
        R0=np.eye(2); R1=givens(2,0,1,np.pi/4)
        l=objective(blocks,"UU.self.share.0")
        self.assertAlmostEqual(l(R0),0.)
        self.assertAlmostEqual(l(R1),1.)
        np.testing.assert_allclose(blocks["G"],blocks["GM"]+blocks["GC"],atol=1e-12)
        np.testing.assert_allclose(blocks["G"],blocks["GX"]+blocks["GV"],atol=1e-12)
        # Compare actual transformed AD samples to tensor moment contraction.
        import torch
        rot=torch.tensor(R1,dtype=torch.float64)
        def fr(w):return f(torch.cat([rot.T@w[:2],w[2:]]))
        direct,_=derivatives(fr,V@R1.T,X,np.ones(len(X),bool),order=3,chunk=32)
        for b in RANK:
            E=Features(blocks,R1).energy(b)
            np.testing.assert_allclose(E,Features(direct,R0).energy(b),atol=2e-11,rtol=2e-11)
        # Every registered metric should be invariant under signed permutations.
        P=np.array([[0.,-1.],[1.,0.]])
        reg=Registry(blocks); Rgeneric=givens(2,0,1,.237)
        a=reg.many(Rgeneric); b=reg.many(P@Rgeneric)
        np.testing.assert_allclose(a[:len(REG)],b[:len(REG)],atol=2e-10,equal_nan=True)
        for mid in ("L03|Fz.A+B+C","L03|SL0.UXUU.e0.01","L06|B08.M03.c0.03"):
            self.assertAlmostEqual(reg.objective(mid)(R1),reg.objective(mid)(P@R1))
        self.assertAlmostEqual(reg.objective("CTRL.E02")(R1),reg.objective("L06|B08.M03.c0.03")(R1))
    def test_single_X(self):
        k=2; x=self.rng.normal(size=(30,1,k)); b={"UX":moment(x)}
        l=objective(b,"CTRL.E02")
        for q in haar(k,20,self.rng):
            self.assertAlmostEqual(l(q),1/1.03)
    def test_column_mask(self):
        V=self.rng.normal(size=(4,2)); X=np.array([[0.,.2],[.4,0.],[.6,.7]])
        f=lambda w:w[0]*w[2]+2*w[1]*w[3]
        mask=np.array([[False,True],[True,False],[True,True]])
        b,m=derivatives(f,V,X,mask,order=2,chunk=16)
        np.testing.assert_allclose(Features(b,np.eye(2)).get("UX"),[[1.,0.],[0.,4.]])
        np.testing.assert_allclose(m["column_coverage"],[2/3,2/3])
    def test_mask(self):
        V=self.rng.normal(size=(4,2)); X=np.array([[0.],[.2],[1.]])
        f=lambda w:w[0]*w[2]+w[1]**2
        b,m=derivatives(f,V,X,np.array([False,True,False]),order=2,chunk=16)
        self.assertEqual(m["n_points"],12)
        self.assertEqual(m["n_interior_points"],4)
        np.testing.assert_allclose(b["UU"],b["UU_IN"],atol=1e-12)
        self.assertEqual(b["JX"].shape[0],3)

if __name__=="__main__":unittest.main(verbosity=2)
