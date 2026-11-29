import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=OUT
z=np.load(S+'canyon_z.npy')
zr=ndimage.rotate(z,42,reshape=False,order=3,mode='constant',cval=np.nan)
np.save(S+'canyon_zr.npy',zr)
gy,gx=np.gradient(zr,2.0); sl=np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy)
hs=np.sin(.6)*np.cos(sl)+np.cos(.6)*np.sin(sl)*np.cos(np.radians(30)-asp)
fig,ax=plt.subplots(figsize=(12,12)); ax.imshow(hs,cmap='gray'); ax.set_xticks(range(0,800,50)); ax.set_yticks(range(0,800,25)); ax.grid(alpha=.4,lw=.5)
ax.tick_params(labelsize=7); fig.tight_layout(); fig.savefig(S+'canyon_rot.png',dpi=70)
