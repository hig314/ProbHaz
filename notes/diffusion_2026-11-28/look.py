import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import sys; pass
import numpy as np, rasterio, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from rasterio.windows import Window
from common import load_site
S=OUT
site=load_site('homer'); T=site['transform']
sites={'woodard':(583068,6614644),'canyon':(600756,6624104)}
E=np.load('data/homer/edges/edges.npz')
for name,(x,y) in sites.items():
    c,r=~T*(x,y); c,r=int(c),int(r); h=400
    with rasterio.open(site['dir']/'grid'/'surface.tif') as f: z=f.read(1,window=Window(c-h,r-h,2*h,2*h)).astype(float)
    gy,gx=np.gradient(z,2.0); az,alt=np.radians(315),np.radians(35)
    sl=np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy)
    hs=np.sin(alt)*np.cos(sl)+np.cos(alt)*np.sin(sl)*np.cos(az-asp)
    fig,ax=plt.subplots(1,2,figsize=(16,8))
    ext=[-h*2,h*2,h*2,-h*2]
    ax[0].imshow(hs,cmap='gray',extent=ext); ax[0].contour(np.linspace(-h*2,h*2,2*h),np.linspace(-h*2,h*2,2*h),z,levels=np.arange(0,400,10),colors='orange',linewidths=0.3)
    sel=(abs(E['col']-c)<h)&(abs(E['row']-r)<h)
    ax[1].imshow(hs,cmap='gray',extent=ext)
    sc=ax[1].scatter((E['col'][sel]-c)*2,(E['row'][sel]-r)*2,c=E['r_width'][sel],s=0.3,cmap='viridis',vmin=1,vmax=6)
    plt.colorbar(sc,ax=ax[1],label='width m')
    for a in ax: a.plot(0,0,'r+',ms=15); a.set_xticks(range(-800,801,200)); a.set_yticks(range(-800,801,200)); a.grid(alpha=.3)
    fig.suptitle(f'{name}: m from point (x right=E, y down=S)'); fig.tight_layout(); fig.savefig(S+name+'.png',dpi=80)
    np.save(S+name+'_z.npy',z)
