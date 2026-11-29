"""Rounding of convex crests and rims near a point: crest cells found on a lightly
smoothed surface, then a diffused-corner fit (erf in slope) to the heights along a short
stacked profile across each, drawn on the unsmoothed DEM."""
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'

import sys, warnings; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]/'model')); sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]/'prep'))
import numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit
from scipy.special import erf
warnings.filterwarnings('ignore')
from edge_diffusion import hessian, most_convex, sample_profiles
CELL=2.0
PP=dict(samples=61, step_m=1.0, stack=3, stack_step_m=2.0)   # +-30 m, 3 parallel lines 2 m apart
W=24.0

def corner(x,z0,x0,sig,sa,sb):
    u=(x-x0)/sig; Phi=0.5*(1+erf(u/np.sqrt(2))); phi=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    return z0+sa*(x-x0)-(sa-sb)*((x-x0)*Phi+sig*phi)

def crests(z, conv_min=0.01):
    cs,ec,er=most_convex(*(ndimage.gaussian_filter(a,1.5) for a in hessian(z,CELL)))
    rr,cc=np.nonzero(cs>=conv_min)
    e_c,e_r=ec[rr,cc],er[rr,cc]; c0=cs[rr,cc]
    side=lambda s: ndimage.map_coordinates(cs,[rr+s*e_r,cc+s*e_c],order=1,mode='nearest')
    k=(c0>=side(1))&(c0>=side(-1))
    return rr[k],cc[k],e_c[k],e_r[k]

def fit(z, rr, cc, e_c, e_r):
    zf=ndimage.spline_filter(z.astype('float64'),order=3,mode='nearest')
    prof=sample_profiles(zf,rr.astype(float),cc.astype(float),e_c,e_r,PP,cell=CELL)
    x=(np.arange(PP['samples'])-(PP['samples']-1)/2)*PP['step_m']
    w=np.abs(x)<=W
    out=[]
    for p in prof:
        X,Z=x[w],p[w]
        s=np.gradient(Z,X); sa0,sb0=s[:6].mean(),s[-6:].mean()
        flip=abs(sa0)>abs(sb0)
        if flip: X,Z,sa0,sb0=-X[::-1],Z[::-1],-sb0,-sa0
        try:
            P,C=curve_fit(corner,X,Z,p0=[Z[len(Z)//2],0,2,sa0,sb0],bounds=([-1e4,-6,0.05,-3,-3],[1e4,6,15,3,3]))
            r=Z-corner(X,*P)
            out.append((P[2],np.sqrt(C[2,2]),P[3],P[4],r.std(),P[1]))
        except Exception:
            out.append((np.nan,)*6)
    a=np.array(out)
    return dict(sig=a[:,0],se=a[:,1],sa=a[:,2],sb=a[:,3],rms=a[:,4],x0=a[:,5])

def good(f, min_angle=15, max_rms=0.2):
    ang=np.degrees(np.arctan(f['sa'])-np.arctan(f['sb']))
    return (ang>=min_angle)&(f['rms']<=max_rms)&(f['se']<0.5)&(np.abs(f['x0'])<4)&np.isfinite(f['sig']), ang
