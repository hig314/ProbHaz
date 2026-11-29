import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import numpy as np, warnings
from scipy.optimize import curve_fit
from scipy.special import erf
from scipy import ndimage
warnings.filterwarnings('ignore')
S=OUT
D=np.load(S+'old_sections.npz')
def corner(x,z0,x0,sig,sa,sb):
    u=(x-x0)/sig; Phi=0.5*(1+erf(u/np.sqrt(2))); phi=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    return z0+sa*(x-x0)-(sa-sb)*((x-x0)*Phi+sig*phi)
def fit_side(x,p,sgn):
    # orient so +x runs from the upper surface into the gully: sgn=-1 for the left rim
    xx=-x if sgn<0 else x; pp=p
    o=np.argsort(xx); xx,pp=xx[o],pp[o]
    xx=-xx  # now x increases from gully centre outward... simpler: work in distance from centre d>0, upper surface at large d
    d=-xx; o=np.argsort(d); d,pp=d[o],pp[o]
    s=np.gradient(ndimage.gaussian_filter1d(pp,1.5),d)  # dz/dd: positive on sidewall, ~0 on surface
    side=(d>3)&(d<100)
    sw=np.nanmax(s[side]); 
    # rim: the outermost place where the slope is half the sidewall's
    cand=np.where(side&(s>=0.5*sw))[0]
    if len(cand)==0: return None
    drim=d[cand.max()]
    w=(d>drim-14)&(d<drim+20)
    X=-(d[w]-drim); Z=pp[w]   # X>0 into the gully (steep side), X<0 on the upper surface
    try:
        P,C=curve_fit(corner,X,Z,p0=[Z.mean(),0,2,0,-sw],bounds=([-1e3,-8,0.05,-0.3,-3],[1e3,8,15,0.3,0]))
    except Exception: return None
    r=Z-corner(X,*P)
    return dict(sig=P[2],sig_se=np.sqrt(C[2,2]),sa=P[3],sb=P[4],rms=r.std())
out={}
for n in D.files:
    P=D[n]; x=(np.arange(P.shape[1])-P.shape[1]//2)*2.0
    rows=[]
    for p in P:
        for sgn in (-1,1):
            r=fit_side(x,p,sgn)
            if r and r['rms']<0.25 and np.degrees(np.arctan(-r['sb']))>20 and r['sig_se']<1: rows.append(r)
    sig=np.array([r['sig'] for r in rows]); sb=np.degrees(np.arctan(-np.array([r['sb'] for r in rows]))); sa=np.degrees(np.arctan(np.array([r['sa'] for r in rows])))
    out[n]=sig
    print(f"{n}: {len(rows)}/{2*len(P)} rim fits kept; sigma m p10/25/50/75/90 {np.percentile(sig,[10,25,50,75,90]).round(2)}; sidewall {np.median(sb):.0f} deg, upper side {np.median(sa):.1f} deg")
allsig=np.concatenate(list(out.values())); np.save(S+'rim_sig.npy',allsig)
print('all', len(allsig), np.percentile(allsig,[10,25,50,75,90]).round(2))
