import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import numpy as np
exec(open(_os.path.join(_HERE,'rimfit.py')).read().split('out={}')[0])
allr=[]
for n in D.files:
    P=D[n]; x=(np.arange(P.shape[1])-P.shape[1]//2)*2.0
    for p in P:
        for sgn in (-1,1):
            r=fit_side(x,p,sgn)
            if r: allr.append(r)
sig=np.array([r['sig'] for r in allr]); rms=np.array([r['rms'] for r in allr]); se=np.array([r['sig_se'] for r in allr]); sb=np.degrees(np.arctan(-np.array([r['sb'] for r in allr])))
kept=(rms<0.25)&(sb>20)&(se<1)
print('all fits',len(sig),'kept',kept.sum())
print('kept   sigma p25/50/75',np.percentile(sig[kept],[25,50,75]).round(2))
rej=~kept
print('reject sigma p25/50/75',np.percentile(sig[rej],[25,50,75]).round(2),' reasons: rms',(rms[rej]>=0.25).sum(),'wall<20',(sb[rej]<=20).sum(),'se',(se[rej]>=1).sum())
m=rej&(sb>20)&(rms<0.6); print('rejected but wall>20 and rms<0.6: n',m.sum(),'sigma p25/50/75',np.percentile(sig[m],[25,50,75]).round(2))
