"""Evaluation only: rescores every saved Lab 15 DSC configuration (TEST correlation matrices) by the rough and the higher standard.   python score_lab15_dsc.py <Lab 15 DSC output folder>"""
import glob,os,re,numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
import sys; from pathlib import Path; O=sys.argv[1].rstrip('/')+'/'
rows=[]
for r in 'DSCA01 DSCA02 DSCA03 DSCC01 DSCC02 DSCD01 DSCE01 DSCF01 DSCF02 DSC_REF00'.split():
    for f in glob.glob(O+r+'/eval/**/*_UT.npz',recursive=True):
        b=os.path.basename(f)[:-7]; toy=b.split('_')[0]; fr='s9_2' if '_s9_2' in b else 's9'; z=np.load(f)
        for k in z.files:
            if not k.endswith('__signed_UT'): continue
            A=np.abs(z[k]); c,mode=k[:-11].rsplit('__',1)
            if not np.isfinite(A).all(): rows.append((r,toy,fr,c,mode,0,0,1,-1)); continue
            i,j=linear_sum_assignment(-A); B=A[:,j] if (i==np.arange(len(A))).all() else None; d=np.diag(B); X=B-2*np.eye(len(B)); rows.append((r,toy,fr,c,mode,d.mean(),d.min(),X.max(),(d-np.maximum(X.max(0),X.max(1))).min()))
D=pd.DataFrame(rows,columns='run toy frame config mode MCC MCC_min leak margin'.split()); D['rough']=(D.MCC_min>.55)&(D.margin>0); D['high']=(D.MCC>=.8)&(D.leak<=.4)&(D.margin>0)
g=D.groupby(['run','frame','config','mode']).agg(n=('toy','nunique'),rough=('rough','sum'),high=('high','sum'),MCC=('MCC','mean')).reset_index()
g['ica_type']=g.config.str.contains('latent|kurt')|(g.run=='DSC_REF00'); g.sort_values(['ica_type','rough','high'],ascending=[True,False,False]).to_csv(Path(__file__).resolve().parent/'lab15_dsc_rescored.csv',index=False,float_format='%.4f'); print(g[~g.ica_type].rough.describe())
