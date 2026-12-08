from baseline import *
import time,hashlib
SCALES=(7,11,13)
def gate(x):
    w=int(np.sqrt(x.shape[1]));p=x.reshape(-1,w,w);r=w//2
    phase=p[:,r-1:r+2,r-1:r+2]>=128
    gy,gx=np.gradient(p,axis=(1,2))
    a=(gx*gx).mean((1,2));d=(gy*gy).mean((1,2));b=(gx*gy).mean((1,2))
    gap=np.hypot(a-d,2*b);ratio=(a+d-gap)/(a+d+gap+1e-10)
    return np.where(phase.all((1,2)),1,np.where(~phase.any((1,2)),0,np.where(ratio>=.2,3,2)))
def key(xy):
    u=xy[:,0].astype('uint64')*2654435761+xy[:,1].astype('uint64')*2246822519+3266489917
    u=(u^(u>>16))*2246822519
    return ((u^(u>>13))%4294967291).astype(float)/4294967291
def phi(z,m,kind):
    p=kind.startswith('pix');center=m['pmean'] if p else m['mean'];a=z-center
    tau=m['ptau'] if p else m['tau']
    if kind=='M1a':tau=m['shared']
    alpha=m['palpha'] if p else m['alpha'] if kind.startswith('M1c') or kind=='linear_gain' else 1.
    if kind=='scale':return a*m['scale']+center
    if kind=='linear_gain':return a*(1+alpha)+center
    if kind=='zero':alpha=0.
    return z+alpha*np.sign(a)*np.maximum(abs(a)-tau,0)
def rankgain(v):return np.argsort(np.argsort(v,kind='stable'),kind='stable')*(2/(len(v)-1))
def fit():
    arr=np.load(OLD/'results/synthetic_fit.npz')['images'];van=np.load(OLD/'results/synthetic_validation.npz')['images']
    meta=read(OLD/'results/synthetic_fit.csv');ids=np.array([r['id'] for r in meta]);xy=np.array([[int(r['px'])-int(r['ox']),int(r['py'])-int(r['oy'])] for r in meta])
    stats=[];checks=[];counts=[]
    for w in SCALES:
        x,n,e,y=[crop(a,w) for a in arr];cal=crop(van[1],w)
        old=np.load(OLD/f'results/model_{w}.npz');U,b=old['U'],old['b'];z=x@U.T+b;zy=y@U.T+b
        m=dict(U=U,b=b,mean=z.mean(0),pmean=x.mean(0))
        centered=cal@U.T+b-m['mean'];m['tau']=np.quantile(abs(centered),.95,axis=0);m['shared']=np.quantile(abs(centered),.95)
        m['ptau']=np.quantile(abs(cal-m['pmean']),.95,axis=0);m['scale']=1/np.sqrt(centered.var(0)+1)
        def alpha(u,v):return rankgain((u*u).mean(0)/(1+(v*v).mean(0)))
        m['alpha']=alpha((e-x)@U.T,(n-x)@U.T);m['palpha']=alpha(e-x,n-x)
        def train(name,source,target,idx):
            tick=time.process_time();a,c=ridge(source[idx],target[idx]);m[name+'_W']=a;m[name+'_c']=c
            stats.append(dict(scale=w,model=name,n=len(idx),cpu_s=time.process_time()-tick))
        allidx=np.arange(len(x));g=gate(x)
        # Independent partitions with the same training counts (ties broken by spatial hash).
        prop=np.cumsum(np.bincount(g,minlength=4))[:-1]
        for mode,vec in [('shuf',key(xy)),('intensity',x.mean(1)+key(xy)*1e-6)]:
            order=np.argsort(vec,kind='stable');labels=np.empty(len(x),int)
            for k,part in enumerate(np.split(order,prop)):labels[part]=k
            m[mode+'_cuts']=np.sort(vec)[np.minimum(prop,len(x)-1)]
            m[mode+'_labels']=labels
        for tag,idx in [('base',allidx)]+[(str(seed),np.concatenate([np.flatnonzero(ids==i) for i in np.random.default_rng(seed).choice(np.unique(ids),len(np.unique(ids)),replace=True)])) for seed in (17,91)]:
            train('global'+tag,zy,z,idx)
            if w==11:
                for name in (['M1a','M1b','M1c','pixNL','linear_gain','scale','zero'] if tag=='base' else ['M1c']):
                    if tag!='base':
                        m['alpha'+tag]=alpha(((e-x)@U.T)[idx],((n-x)@U.T)[idx])
                    pars=m if tag=='base' else dict(m,alpha=m['alpha'+tag])
                    pix=name=='pixNL'
                    train(name+tag,phi(y if pix else zy,pars,name),x if pix else z,idx)
            for mode,labels,num in [('four',g,4)]+([('two',(g>=2).astype(int),2),('shuf',m['shuf_labels'],4),('intensity',m['intensity_labels'],4),('pixels',g,4)] if tag=='base' else []):
                for k in range(num):
                    part=idx[labels[idx]==k];fallback=len(part)<2*w*w
                    counts.append(dict(w=w,seed=tag,mode=mode,group=k,n=len(part),fallback=int(fallback)))
                    if fallback:part=idx
                    pix=mode=='pixels';train(mode+tag+str(k),y if pix else zy,x if pix else z,part)
        err=abs((zy-b)@U-y).max()
        u=m['globalbase_W'];c=m['globalbase_c']
        eq=abs((zy@u+c-b)@U-(y@old['pixelA']+old['pixelAc'])).max()
        zero=abs((zy@u+c)-(zy@m['zerobase_W']+m['zerobase_c'])).max() if w==11 else 0.
        assert max(err,eq,zero)<1e-7
        checks.append(dict(w=w,inverse=err,pixel_equivalence=eq,alpha0=zero))
        # Persist all weights; coordinate-to-pixel affine kernels are derived exactly during load.
        np.savez_compressed(R/f'model{w}.npz',**{k:v for k,v in m.items() if not k.endswith('_labels')})
    save('fit',stats);save('groups',counts);save('consistency',checks)
def load(w):
    m=dict(np.load(R/f'model{w}.npz'));U,b=m['U'],m['b']
    for k in list(m):
        if k.endswith('_W') and k.startswith(('global','four','two','shuf','intensity','pixels')):
            name=k[:-2];a=m[k];c=m[name+'_c']
            if name.startswith('pixels'):m[name]=(np.eye(len(b))-a,-c)
            else:m[name]=(np.eye(len(b))-U.T@a@U,(b-b@a-c)@U)
    return m
def evaluate_patch(m,x,y,xy,names):
    out={};g=None;z=None
    for n in names:
        if n=='distance':
            out[n]=np.broadcast_to(np.sqrt(((y-x)**2).mean(1))[:,None],y.shape);continue
        if n.startswith(('M1','linear_gain','scale','pixNL')):
            pix=n=='pixNL';suf=next((t for t in ('17','91') if n.endswith(t)),'base');base=n[:-len(suf)] if suf!='base' else n
            params=m if suf=='base' else dict(m,alpha=m['alpha'+suf])
            if z is None:z=y@m['U'].T+m['b']
            yy=y if pix else z;pred=phi(yy,params,base)@m[n+('base' if suf=='base' else '')+'_W']+m[n+('base' if suf=='base' else '')+'_c']
            out[n]=yy-pred if pix else (yy-pred)@m['U'];continue
        if n.startswith('global'):
            a,c=m[n];out[n]=y@a+c;continue
        if g is None:g=gate(x)
        labels=(g>=2).astype(int) if n.startswith('two') else g
        if n.startswith(('shuf','intensity')):
            mode='shuf' if n.startswith('shuf') else 'intensity';h=key(xy)
            labels=np.searchsorted(m[mode+'_cuts'],h if mode=='shuf' else x.mean(1)+h*1e-6,side='right')
        residual=np.empty_like(y)
        for j in np.unique(labels):
            ix=labels==j;a,c=m[n+str(j)];residual[ix]=y[ix]@a+c
        out[n]=residual
    return out
if __name__=='__main__':fit()
