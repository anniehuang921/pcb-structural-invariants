"""One feature value per non-overlapping, registered, co-located square tile."""
from functools import lru_cache
import numpy as np

@lru_cache(None)
def terminals(w):
    r,c=np.indices((w,w)); m=w//2; sw=max(1,w//4)
    return [(a,b) for a,b in [
        ((c==0)&(abs(r-m)<=sw),(c==w-1)&(abs(r-m)<=sw)),
        ((r==0)&(abs(c-m)<=sw),(r==w-1)&(abs(c-m)<=sw)),
        (((r==0)&(c<=sw))|((c==0)&(r<=sw)),((r==w-1)&(c>=w-1-sw))|((c==w-1)&(r>=w-1-sw))),
        (((r==0)&(c>=w-1-sw))|((c==w-1)&(r<=sw)),((r==w-1)&(c<=sw))|((c==0)&(r>=w-1-sw))) ]]

def paths(mask):
    """Bit-parallel 8-neighbor flood fill inside each tile, seeded on one terminal."""
    n,w,_=mask.shape
    powers=np.left_shift(np.uint16(1),np.arange(w,dtype=np.uint16))
    def pack(m):return np.sum(m*powers,axis=-1,dtype=np.uint16)
    eligible=pack(mask)
    outputs=[]
    for a,b in terminals(w):
        dest=pack(b)
        reach=eligible & pack(a)
        for _ in range(w*w):
            horizontal=reach|(reach<<1)|(reach>>1)
            spread=horizontal.copy()
            spread[:,1:] |= horizontal[:,:-1]
            spread[:,:-1] |= horizontal[:,1:]
            spread &= eligible
            if np.array_equal(spread,reach):break
            reach=spread
        outputs.append(np.any(reach&dest,axis=1))
    return np.stack(outputs,axis=1)

def width(x,y):
    n,w,_=x.shape;mid=w//2
    rr,cc=np.indices((w,w));g=x.astype(np.float32)
    count=np.maximum(1,g.sum((1,2)))
    def mean(grid):return (g*grid).sum((1,2))/count
    u,v=mean(cc),mean(rr)
    xx,yy,xy=mean(cc**2)-u*u,mean(rr**2)-v*v,mean(rr*cc)-u*v
    gap=np.hypot(xx-yy,2*xy)
    axis=.5*np.arctan2(2*xy,xx-yy)
    cs,sn=np.cos(axis),np.sin(axis)
    valid=x[:,mid,mid] & (gap>0) & ((xx+yy+gap)>=2*(xx+yy-gap))
    grid=np.arange(-mid,mid+.25,.5)[None,:]
    row=np.arange(n)[:,None];m=grid.shape[1]//2
    differences=[]
    for offset in (-1,0,1):
        i=np.floor(mid+0.5+offset*sn[:,None]+cs[:,None]*grid).astype(int)
        j=np.floor(mid+0.5+offset*cs[:,None]-sn[:,None]*grid).astype(int)
        inside=(i>=0)&(i<w)&(j>=0)&(j<w)
        def chord(mask):
            sample=mask[row,i.clip(0,w-1),j.clip(0,w-1)]
            lo=sample[:,:m+1][:,::-1];hi=sample[:,m:]
            left=np.logical_and.accumulate(lo,axis=1).sum(1)
            right=np.logical_and.accumulate(hi,axis=1).sum(1)
            bounded=(left<=m)&(right<=m)&inside[row[:,0],m-left.clip(0,m)]&inside[row[:,0],m+right.clip(0,m)]
            return np.maximum(0,(left+right-1)*.5),bounded
        a,ok=chord(x);b,ok2=chord(y)
        differences.append(np.where(valid&ok&ok2&(a>0),np.abs(a-b),np.nan))
    d=np.array(differences).T
    ok=np.isfinite(d).any(1)
    out=np.zeros(n);out[ok]=np.nanmedian(d[ok],axis=1)
    return out,ok

def scores(x,y):
    a=x.astype(np.float32);b=y.astype(np.float32)
    rms=np.sqrt(np.mean((a-b)**2,axis=(1,2)))
    fg=a>=128; q=b>=128
    continuity=(paths(fg)&~paths(q)).mean(1)
    width_score,ok=width(fg,q)
    a-=a.mean((1,2),keepdims=True);b-=b.mean((1,2),keepdims=True)
    ea=(a*a).sum((1,2));eb=(b*b).sum((1,2))
    denom=np.sqrt(ea*eb)
    corr=np.divide((a*b).sum((1,2)),denom,out=np.zeros_like(ea),where=denom>0)
    corr[(ea==0)&(eb==0)]=1
    return np.column_stack((continuity,width_score,1-np.clip(corr,-1,1),rms)),ok
