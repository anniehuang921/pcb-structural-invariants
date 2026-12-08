import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
from data import cfg
from restoration import scores
def infer(t,q,m,w,limited=False,keep_maps=False,scorer=scores):
    # Offset grid; only fully supported interior is evaluated.
    h,k=t.shape;step=min(4,max(1,w//2));rad=w//2
    view=lambda im:windows(im,(w,w))[::step,::step]
    tv,qv=view(t),view(q);ny,nx=tv.shape[:2]
    gy,gx=np.gradient(t.astype(float)/255) if not limited else (None,None)
    if gx is not None:gx,gy=view(gx),view(gy)
    maps={};weights=np.zeros((h,k))
    for iy in range(w):
        for ix in range(w):weights[iy:iy+ny*step:step,ix:ix+nx*step:step]+=1
    for lo in range(0,ny,12):
        stop=min(lo+12,ny)
        flat=lambda a:a[lo:stop].reshape(-1,w*w).astype(float)
        gxgy=None if limited else (flat(gx),flat(gy))
        out=scorer(m,flat(tv),flat(qv),limited,gxgy)
        for name,a in out.items():
            if name not in maps:maps[name]=np.zeros((h,k) if a.ndim==2 else (ny,nx))
            if a.ndim==1:maps[name][lo:stop]=a.reshape(-1,nx);continue
            z=a.reshape(-1,nx,w,w)
            for iy in range(w):
                for ix in range(w):
                    maps[name][lo*step+iy:stop*step+iy:step,ix:ix+nx*step:step]+=z[:,:,iy,ix]
    margin=cfg['margin'];cell=cfg['cell']
    cy,cx=(h-2*margin)//cell,(k-2*margin)//cell
    result={};signed={}
    for name,a in maps.items():
        if a.shape==(ny,nx):
            vals=np.zeros((h,k))
            vals[rad:rad+ny*step:step,rad:rad+nx*step:step]=a
        else:
            residual=a/np.maximum(1,weights)
            if keep_maps:signed[name]=residual
            vals=abs(residual)
        region=vals[margin:margin+cy*cell,margin:margin+cx*cell]
        v=np.round(region.reshape(cy,cell,cx,cell).transpose(0,2,1,3).reshape(-1,cell**2),8)
        indices=v.argmax(1)
        result[name]=(v[np.arange(len(v)),indices],indices.astype('uint8'))
    return result,signed,ny*nx*w*w*8
