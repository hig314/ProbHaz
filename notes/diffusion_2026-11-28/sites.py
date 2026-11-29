import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import sys; SC=OUT; pass
from crestfit import *
import rasterio, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from rasterio.windows import Window
from rasterio.warp import transform
from common import load_site
site=load_site('homer'); T=site['transform']
P={'knife ~100 yr':(59.75836,-151.16956),'perm. gully':(59.76349,-151.17487),'ice-marg. 1':(59.76681,-151.16514),'ice-marg. 2':(59.79051,-151.11939),
   'ice-marg. 3':(59.79480,-151.10928),'moraine 1':(59.74328,-151.40087),'moraine 2':(59.66400,-151.58032),'moraine 3':(59.66828,-151.67401)}
xs,ys=transform('EPSG:4326','EPSG:6334',[p[1] for p in P.values()],[p[0] for p in P.values()])
H=200; R=int(sys.argv[1]) if len(sys.argv)>1 else 120
fig,axs=plt.subplots(2,4,figsize=(24,12.5)); res={}
for ax,(name,X,Y) in zip(axs.flat,zip(P,xs,ys)):
    c,r=~T*(X,Y); c,r=int(c),int(r)
    with rasterio.open(site['dir']/'grid'/'surface.tif') as f: z=f.read(1,window=Window(c-H,r-H,2*H,2*H)).astype(float)
    rr,cc,ec,er=crests(z)
    d=np.hypot(rr-H,cc-H)*CELL; m=d<=R; rr,cc,ec,er=rr[m],cc[m],ec[m],er[m]
    fr=fit(z,rr,cc,ec,er); g,ang=good(fr)
    res[name]=dict(sig=fr['sig'][g],ang=ang[g],rr=rr[g],cc=cc[g],sa=fr['sa'][g],sb=fr['sb'][g])
    gy,gx=np.gradient(z,CELL); sl=np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy)
    hs=np.sin(.6)*np.cos(sl)+np.cos(.6)*np.sin(sl)*np.cos(np.radians(315)-asp)
    ax.imshow(hs,cmap='gray',extent=[-H*2,H*2,H*2,-H*2])
    sc=ax.scatter((cc[g]-H)*2,(rr[g]-H)*2,c=fr['sig'][g],s=4,cmap='viridis',vmin=0.5,vmax=5)
    ax.add_patch(plt.Circle((0,0),R,fill=False,color='r',lw=.6)); ax.plot(0,0,'r+',ms=12)
    q=np.percentile(fr['sig'][g],[25,50,75]).round(2) if g.sum() else '-'
    ax.set_title(f'{name}: {g.sum()} fits, sigma p25/50/75 {q}',fontsize=10); ax.tick_params(labelsize=7)
plt.colorbar(sc,ax=axs,shrink=.6,label='fitted sigma, m'); fig.savefig(SC+'sites.png',dpi=60)
np.save(SC+'sites_res.npy',res,allow_pickle=True)
for k,v in res.items():
    s=v['sig']
    if len(s): print(f"{k:14s} n={len(s):4d} sigma p10/25/50/75/90 {np.percentile(s,[10,25,50,75,90]).round(2)}  angle p50 {np.median(v['ang']):.0f}")
