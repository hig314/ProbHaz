import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import sys; pass
from crestfit import *
from edge_diffusion import synthetic_grid
t=lambda d: np.tan(np.radians(d))
print('kind       true_sig  angle noise | n_ok  fitted p10/50/90')
for kind,(sa,sb) in [('rim',(0,-t(30))),('knife',(t(35),-t(35))),('moraine',(t(15),-t(15)))]:
    for nz in (0.0,0.05):
        for sig in (0.0,1,2,4,6):
            for th in (0,30):
                z=synthetic_grid(np.radians(th),sa,sb,sig,'reset',noise=nz,n=120)
                rr,cc,ec,er=crests(z)
                m=(abs(rr-60)<30)&(abs(cc-60)<30); rr,cc,ec,er=rr[m],cc[m],ec[m],er[m]
                f=fit(z,rr,cc,ec,er); g,_=good(f)
                q=np.percentile(f['sig'][g],[10,50,90]).round(2) if g.sum() else '-'
                print(f'{kind:8s} {sig:6.1f} {th:6.0f} {nz:5.2f} | {g.sum():4d}/{len(rr):<4d} {q}')
