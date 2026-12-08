from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'multi-structure'))
from run import pcb,centers
from features import paths

@lru_cache(maxsize=8)
def grid(shape,direction):
    h,w=shape
    iy,ix=np.indices(shape,dtype=np.int32)
    if direction=='vertical':return iy.T,ix.T
    slope={'horizontal':0,'down':1,'up':-1}[direction]
    return (iy+slope*ix)%h,ix

def intervals(mask,iy):
    """Per pixel start and end of the run, cutting diagonal wraparound."""
    n=mask.shape[1]
    j=np.arange(n,dtype=np.int16)[None,:]
    cut=(mask[:,1:]!=mask[:,:-1])|(np.abs(np.diff(iy,axis=1))>1)
    start=np.maximum.accumulate(np.where(np.pad(cut,((0,0),(1,0)),constant_values=True),j,0),axis=1)
    end=np.minimum.accumulate(np.where(np.pad(cut,((0,0),(0,1)),constant_values=True),j,n-1)[:,::-1],axis=1)[:,::-1]
    return start,end

def geometry(t,y,w=11):
    ny,nx=(np.array(t.shape)-16)//w
    best=np.full(t.shape,np.inf);change=np.full(t.shape,np.nan)
    for name,dy,dx in [('horizontal',0,1),('vertical',1,0),('down',1,1),('up',-1,1)]:
        iy,ix=grid(t.shape,name);a=t[iy,ix]>=128;b=y[iy,ix]>=128
        lo,hi=intervals(a,iy);ql,qh=intervals(b,iy)
        step=np.hypot(dy,dx);length=(hi-lo+1)*step
        idx=np.arange(a.shape[1])[None,:]
        row,col=np.where((idx==(lo+hi)//2)&(length>=3)&(length<=64))
        py,px=iy[row,col],ix[row,col]
        l,h=lo[row,col],hi[row,col]
        length=length[row,col]
        # Only keep sections with observed opposite phase immediately outside both ends.
        def bounded(start,end,yy,xx,c):
            return ((yy+(start-c-1)*dy>=0)&(xx+(start-c-1)*dx>=0)&
                    (yy+(start-c-1)*dy<t.shape[0])&(xx+(start-c-1)*dx<t.shape[1])&
                    (yy+(end-c+1)*dy>=0)&(xx+(end-c+1)*dx>=0)&
                    (yy+(end-c+1)*dy<t.shape[0])&(xx+(end-c+1)*dx<t.shape[1]))
        good=bounded(l,h,py,px,col)&(length<best[py,px])
        for sign in (-1,1):
            sy=py+dx*sign;sx=px-dy*sign
            good&=(sy>=0)&(sx>=0)&(sy<t.shape[0])&(sx<t.shape[1])
            sy=sy.clip(0,t.shape[0]-1);sx=sx.clip(0,t.shape[1]-1)
            rr,cc=(sx,sy) if name=='vertical' else ((sy-dy*sx)%t.shape[0],sx)
            good&=(a[rr,cc]==a[row,col])&(abs((lo[rr,cc]-cc)-(l-col))*step<=2.1)&(abs((hi[rr,cc]-cc)-(h-col))*step<=2.1)
        if not good.any():continue
        row,col,py,px,l,h,length=[v[good] for v in (row,col,py,px,l,h,length)]
        mid=(l+h)/2;dist=np.full(len(l),np.inf);chosen=np.full(len(l),-1);width=np.full(len(l),np.nan);tied=np.zeros(len(l),bool)
        for offset in range(-5,6):
            j=(col+offset).clip(0,a.shape[1]-1);u,v=ql[row,j],qh[row,j]
            delta=abs((u+v)/2-mid)*step
            valid=(a[row,col]==b[row,j])&(u<=h)&(l<=v)&(delta<=4)&bounded(u,v,py,px,col)
            same=valid&(delta==dist)&(chosen!=u);tied|=same
            better=valid&(delta<dist)
            dist[better]=delta[better];chosen[better]=u[better];width[better]=(v[better]-u[better]+1)*step;tied[better]=False
        width[tied]=np.nan
        best[py,px]=length;change[py,px]=width-length
    out=[];counts=[]
    for bright in (True,False):
        py,px=np.where(np.isfinite(best)&((t>=128)==bright))
        keep=(px>=8)&(py>=8)&(px<8+nx*w)&(py<8+ny*w)
        py,px=py[keep],px[keep];idx=(py-8)//w*nx+(px-8)//w
        delta=change[py,px];valid=np.isfinite(delta)
        s=np.zeros(nx*ny);np.maximum.at(s,idx[valid],abs(delta[valid]) if bright else np.maximum(0,-delta[valid]))
        counts.append((len(idx),int(valid.sum()),len(np.unique(idx)),len(np.unique(idx[valid]))));out.append(s)
    return out,counts

def channels(t,q):
    x=pcb.tiles(t,11);y=pcb.tiles(q,11)
    cont=(paths(x>=128)&~paths(y>=128)).mean(axis=1)
    a=x.astype(float);b=y.astype(float);a-=a.mean((1,2),keepdims=True);b-=b.mean((1,2),keepdims=True)
    ea=(a*a).sum((1,2));eb=(b*b).sum((1,2));den=np.sqrt(ea*eb)
    corr=np.divide((a*b).sum((1,2)),den,out=np.zeros_like(den),where=den>0);corr[(ea==0)&(eb==0)]=1
    template=t.astype(float)/255;gy,gx=np.gradient(template)
    gx=pcb.tiles(gx,11);gy=pcb.tiles(gy,11);d=(y.astype(float)-x)/255
    def dot(a,b):return (a*b).sum((1,2))
    aa=dot(gx,gx)+.25;bb=dot(gx,gy);cc=dot(gy,gy)+.25
    u=dot(gx,d);v=dot(gy,d);det=aa*cc-bb*bb
    ax=(cc*u-bb*v)/det;ay=(aa*v-bb*u)/det
    residual=d-ax[:,None,None]*gx-ay[:,None,None]*gy
    geom,counts=geometry(t,q)
    return np.column_stack((cont,geom[0],1-corr.clip(-1,1),geom[1],255*np.sqrt(dot(d,d)/121),255*np.sqrt(dot(residual,residual)/121))),counts
