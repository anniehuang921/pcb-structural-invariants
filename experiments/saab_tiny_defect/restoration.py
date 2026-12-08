import time
import numpy as np
from data import cfg,D,R,save
import sys
sys.path.insert(0,str(D.parent/'saab-geometry'))
from model import basis
def crop(arr,w):
    rad=w//2
    return arr[...,8-rad:9+rad,8-rad:9+rad].reshape(len(arr),-1).astype(float)
def ridge(y,t):
    my=y.mean(0);mt=t.mean(0);u=y-my
    W=np.linalg.solve(u.T@u+len(u)*cfg['ridge_per_sample']*np.eye(u.shape[1]),u.T@(t-mt))
    return W,mt-my@W
def train(arr,w,meta):
    x,n,e,y=[crop(a,w) for a in arr];U,b=basis(x);z=x@U.T+b
    dz=(e-x)@U.T;dn=(n-x)@U.T
    power=lambda a:np.mean(a*a,axis=0)
    ratio=power(dz)/(power(dn)+1);pxratio=power(e-x)/(power(n-x)+1)
    k=max(1,round(w*w*cfg['retained_fraction']))
    ranks=lambda v:np.argsort(-v,kind='stable')[:k]
    sel=ranks(ratio);pixel=ranks(pxratio);ev=z.var(0)
    m=dict(U=U,b=b,mu=z.mean(0),ev=ev,noise=np.sqrt(power(dn)+1),ratio=ratio,sel=sel,pixel=pixel,high=ranks(ev),low=ranks(-ev),random=np.random.default_rng(cfg['seed']+w).permutation(w*w)[:k])
    zy=y@U.T+b
    for label,target in [('A',x),('B',n)]:
        for prefix,source,dest in [('pixel',y,target),('saab',zy,target@U.T+b)]:
            m[prefix+label],m[prefix+label+'c']=ridge(source,dest)
    m['M4'],m['M4c']=ridge(zy[:,sel],(n@U.T+b)[:,sel])
    m['M5'],m['M5c']=ridge(y[:,pixel],n[:,pixel])
    err=max(abs(((zy@m['saab'+t]+m['saab'+t+'c']-b)@U)-(y@m['pixel'+t]+m['pixel'+t+'c'])).max() for t in ('A','B'))
    inv=abs((z-b)@U-x).max()
    assert max(err,inv)<1e-7
    np.savez(R/f'model_{w}.npz',**m)
    rows=[]
    for i in range(w*w):
        rec=dict(channel=i,eigenvalue=ev[i],R=ratio[i],normal_power=power(dn)[i],defect_power=power(dz)[i],joint_power=power((y-x)@U.T)[i])
        for g in ('edge','line','background'):
            vals=z[np.array([a['location']==g for a in meta]),i]
            rec[g+'_mean']=vals.mean();rec[g+'_q10'],rec[g+'_q90']=np.quantile(vals,[.1,.9])
        for s in set(a['shape'] for a in meta):
            idx=np.array([a['shape']==s for a in meta])
            rec[s]=float(np.mean(dz[idx,i]**2)/(np.mean(dn[idx,i]**2)+1))
        rows.append(rec)
    save(f'channels_{w}',rows)
    return m,inv,err
def scores(m,x,y,limited=False,grad=None):
    # Each output is one score per window or one signed residual per pixel.
    U,b=m['U'],m['b'];P=m['pixel'];S=m['sel']
    z=y@U.T+b;sub=z[:,S];p=y[:,P]
    rs=sub-(sub@m['M4']+m['M4c']);rp=p-(p@m['M5']+m['M5c'])
    px=np.zeros_like(y);px[:,P]=rp
    rms=lambda a:np.sqrt(np.mean(a*a,1))
    out=dict(M4=rs@U[S],M5=px,M4_center=rms(rs),M5_center=rms(rp),B0=y-x)
    if limited:return out
    delta=(y-x)@U.T
    for name,key in [('M3','sel'),('random','random'),('high','high'),('low','low')]:out[name]=rms(delta[:,m[key]])
    out['all']=rms(delta);out['M2']=rms(delta/m['noise']);out['B2']=rms((z-m['mu'])/np.sqrt(m['ev']+1))
    w=int(np.sqrt(U.shape[0]))
    if grad is None:
        gy,gx=np.gradient(x.reshape(-1,w,w)/255,axis=(1,2));gx=gx.reshape(x.shape);gy=gy.reshape(x.shape)
    else:gx,gy=grad
    d=(y-x)/255
    dot=lambda a,b:(a*b).sum(1)
    a=dot(gx,gx)+.25;bxy=dot(gx,gy);c=dot(gy,gy)+.25
    dx=dot(gx,d);dy=dot(gy,d);det=a*c-bxy*bxy
    out['B1']=255*rms(d-((c*dx-bxy*dy)/det)[:,None]*gx-((a*dy-bxy*dx)/det)[:,None]*gy)
    for label in ('A','B'):
        out['B3_'+label]=y-(y@m['pixel'+label]+m['pixel'+label+'c'])
        out['M1_'+label]=(z-(z@m['saab'+label]+m['saab'+label+'c']))@U
    return out
