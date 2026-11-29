import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import sys; pass
import numpy as np, rasterio
from rasterio.windows import Window
from scipy import ndimage
from common import load_site
site=load_site('homer'); T=site['transform']
E=np.load('data/homer/edges/edges.npz')
x,y=583068+0,0
def win(name,X,Y,h=400):
    c,r=~T*(X,Y); c,r=int(c),int(r)
    with rasterio.open(site['dir']/'grid'/'slope_30m.tif') as f: s30=f.read(1,window=Window(c-h,r-h,2*h,2*h))
    sel=(abs(E['col']-c)<h)&(abs(E['row']-r)<h)
    dx=(E['col'][sel]-c)*2; dy=(E['row'][sel]-r)*2  # dy down = south
    s=s30[E['row'][sel]-r+h,E['col'][sel]-c+h]
    return sel,dx,dy,s
sel,dx,dy,s=win('canyon',600756,6624104)
# young: steep amphitheatre ground (slope over 30 m > 20 deg) south of the old-surface edge; old: gentle upper surface
young=(s>20)&(dy>-150)
old=(s<12)&~((dy>-150)&(dx>-450))   # upper surface, away from the amphitheatres
old|=(s<12)&(dy<-150)
d={k:E[k][sel] for k in ['dihedral','width','r_width','asym','sa','sb','dS']}
def rep(lab,m):
    for lo,hi in [(8,15),(15,25),(25,90)]:
        g=m&(d['dihedral']>=lo)&(d['dihedral']<hi)
        if g.sum()<30: print(f'  {lab} {lo}-{hi}: n={g.sum()}'); continue
        w=d['r_width'][g]; kt=w**2/2
        print(f"  {lab} dihedral {lo:2d}-{hi:2d}: n={g.sum():6d}  width p25/50/75 {np.percentile(w,[25,50,75]).round(2)}  kt p50 {np.median(kt):.2f} m2  at floor {np.mean(w<=1.09*1.15):.2f}  mean side slopes {np.degrees(np.arctan(np.median(d['sa'][g]))):.0f}/{np.degrees(np.arctan(np.median(d['sb'][g]))):.0f}")
print('canyon (59.743, -151.207)'); rep('YOUNG',young); rep('OLD  ',old)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=OUT
z=np.load(S+'canyon_z.npy'); gy,gx=np.gradient(z,2.0); sl=np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy)
hs=np.sin(.6)*np.cos(sl)+np.cos(.6)*np.sin(sl)*np.cos(np.radians(315)-asp)
fig,ax=plt.subplots(figsize=(11,11)); ax.imshow(hs,cmap='gray',extent=[-800,800,800,-800])
g=old&(d['dihedral']>=15)
sc=ax.scatter(dx[g],dy[g],c=d['r_width'][g],s=3,cmap='plasma',vmin=1,vmax=4); plt.colorbar(sc,shrink=.7,label='width m (old group, dihedral>=15)')
ax.set_xlim(-800,400); ax.set_ylim(100,-800); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(S+'canyon_old.png',dpi=75)
