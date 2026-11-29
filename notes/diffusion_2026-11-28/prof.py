import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=OUT
zr=np.load(S+'canyon_zr.npy')
# (name, row range to search for thalweg, column range): old gullies
G=[('A',(290,370),(60,380)),('B',(400,480),(40,280)),('C',(60,130),(150,470)),('D',(560,620),(60,300)),('E',(190,235),(60,400))]
H=60   # half-width of cross-section, cells (120 m)
res={}
fig,axs=plt.subplots(len(G),3,figsize=(15,3.2*len(G)))
for k,(n,(r0,r1),(c0,c1)) in enumerate(G):
    profs=[]
    for c in range(c0,c1):
        col=ndimage.gaussian_filter1d(zr[:,c],2)
        t=r0+np.nanargmin(col[r0:r1])
        if t-H<0 or t+H>=zr.shape[0]: continue
        p=zr[t-H:t+H+1,c]
        if np.isnan(p).any(): continue
        profs.append(p-p[H])
    P=np.array(profs); m=np.median(P,0)
    x=(np.arange(-H,H+1))*2.0
    res[n]=(x,P)
    a=axs[k,0]; a.plot(x,P.T,color='0.8',lw=.3); a.plot(x,m,'k'); a.set_title(f'{n}: {len(P)} sections ({len(P)*2} m of gully)'); a.set_ylim(m.min()-2,m.max()+2)
    s=np.diff(m)/2; xm=(x[1:]+x[:-1])/2
    axs[k,1].plot(xm,np.degrees(np.arctan(s))); axs[k,1].axhline(0,c='0.7'); axs[k,1].set_title('slope of median section, deg')
    cv=-np.diff(s)/2; axs[k,2].plot(x[1:-1],cv); axs[k,2].axhline(0,c='0.7'); axs[k,2].set_title('-d2z/dx2 (convex +), 1/m')
np.savez(S+'old_sections.npz',**{n:v[1] for n,v in res.items()})
fig.tight_layout(); fig.savefig(S+'old_sections.png',dpi=65)
