import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _ROOT=_os.path.dirname(_os.path.dirname(_HERE))
_sys.path[:0]=[_HERE,_os.path.join(_ROOT,'prep'),_os.path.join(_ROOT,'model')]; _os.chdir(_ROOT)
OUT=_os.path.join(_ROOT,'data/homer/notes/diffusion_2026-11-28')+'/'
import numpy as np
from scipy import ndimage
S=OUT
z=np.load(S+'canyon_z.npy')
hp=z-ndimage.gaussian_filter(z,25)
best=[]
for ang in np.arange(-90,90,2.5):
    r=ndimage.rotate(hp,ang,reshape=False,order=1,mode='constant',cval=np.nan)
    c=r[250:550,250:550]
    # alignment: variance across rows of row-means of the high-pass
    v=np.nanvar(np.nanmean(c,axis=1))
    best.append((v,ang))
best.sort(); print(best[-5:])
