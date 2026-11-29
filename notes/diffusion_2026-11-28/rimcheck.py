import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import numpy as np, sys
sys.argv=['x']; exec(open(_os.path.join(_HERE,'rimfit.py')).read().split('out={}')[0])
rng=np.random.default_rng(1)
def gully(x,sig,off,swdeg=40,depth=25):
    # V gully, rims at +-L, sidewall swdeg, flat outside; each rim a diffused corner; cell-averaged over 2 m (8 points)
    t=np.tan(np.radians(swdeg)); L=depth/t
    sub=(np.arange(8)+0.5)/8*2-1
    z=0
    for s in sub:
        xx=np.abs(x+off+s)
        z=z+corner(-(xx-L),0,0,max(sig,1e-3),0,-t)  # +X into gully
    return z/8
x=(np.arange(121)-60)*2.0
for nz in (0,0.05,0.15):
    for sig in (0.01,1,2,3,5):
        v=[]
        for i in range(200):
            p=gully(x,sig,rng.uniform(0,2))+rng.normal(0,nz,x.size)
            for sgn in (-1,1):
                r=fit_side(x,p,sgn)
                if r and r['rms']<0.25 and r['sig_se']<1: v.append(r['sig'])
        v=np.array(v); print(f'noise {nz:.2f} true sigma {sig:4.1f}: kept {len(v)}/400, fitted p10/50/90 {np.percentile(v,[10,50,90]).round(2)}')
