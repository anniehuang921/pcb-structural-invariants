"""Single-stage affine Saab and synthetic geometric supervision."""
import numpy as np

def basis(samples):
    n=samples.shape[1]
    dc=np.ones(n)/np.sqrt(n)
    v=dc.copy();v[0]-=1
    complement=(np.eye(n)-2*np.outer(v,v)/(v@v))[1:]
    coords=samples@complement.T
    _,vec=np.linalg.eigh(np.cov(coords.T))
    W=np.vstack([dc,vec[:,::-1].T@complement])
    mu=coords.mean(0)@complement
    bias=np.full(n,2*255*np.sqrt(n));bias[0]=0
    return W,bias-W@mu

def reconstruct(image,W,b,d):
    h,w=image.shape
    pad=np.pad(image,((3,(-h-3)%11),(3,(-w-3)%11)),mode='edge')
    a,k=pad.shape
    blocks=pad.reshape(a//11,11,k//11,11).transpose(0,2,1,3).reshape(-1,121)
    z=blocks@W[:d].T+b[:d]
    # Missing coefficients correspond to the mean AC patch (adjusted bias).
    bias=np.full(121,5610.);bias[0]=0
    rec=(z-b[:d])@W[:d]+(bias[d:]-b[d:])@W[d:]
    arr=rec.reshape(a//11,k//11,11,11).transpose(0,2,1,3).reshape(a,k)[3:3+h,3:3+w]
    err=arr-image
    return np.rint(arr).clip(0,255).astype('uint8'),np.max(abs(err)),np.mean(err**2)**.5

def synth(seed,n):
    rng=np.random.default_rng(seed)
    y,x=np.indices((11,11))-5
    sets=[]
    for label in range(4):
        out=[]
        for _ in range(n):
            angle=rng.integers(4)*np.pi/4
            tangent=np.cos(angle)*x+np.sin(angle)*y-rng.integers(-2,3)
            normal=-np.sin(angle)*x+np.cos(angle)*y-rng.integers(-2,3)
            width=rng.choice([1.1,1.6,2.1])
            line=abs(normal)<=width
            local=abs(tangent)<=rng.choice([1.1,2.1,3.1])
            if label==0: edited=line&~((abs(tangent)<=1.1)&line)
            if label==1:
                edited=line.copy()
                if rng.random()<.5:edited|=local&(normal>width)&(normal<=width+1.1)
                else:edited&=~(local&(normal<=width)&(normal>width-1.1))
            if label==2:
                line=line|(normal>width+2.5)
                edited=line|(local&(normal>width)&(normal<=width+1.1))
            if label==3:
                edited=abs(normal+rng.uniform(-1,1))<=width
            delta=(edited.astype(float)-line)*rng.uniform(100,240)
            if label==3:delta+=rng.normal(0,2,(11,11))+rng.uniform(-10,10)
            out.append(delta.ravel())
        sets.append(np.asarray(out))
    return sets

def geometry(W):
    Z=[v@W.T for v in synth(571,900)]
    projections=[]
    for i,positive in enumerate(Z[:3]):
        negative=np.vstack([v for j,v in enumerate(Z) if j!=i])
        cov=negative.T@negative/len(negative)+100*np.eye(len(W))
        e,u=np.linalg.eigh(cov)
        whitening=(u/e**.5)@u.T
        white=positive@whitening
        _,v=np.linalg.eigh(white.T@white)
        h=whitening@v[:,-3:]
        projections.append(h/np.linalg.norm(h,axis=0))
    return np.array(projections)

def projected(z,hs):
    return np.column_stack([np.mean((z@h)**2,axis=1)**.5 for h in hs])
