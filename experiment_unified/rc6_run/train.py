from core import *
C=np.array([i*11+j for i in range(4,7) for j in range(4,7)]);O=np.setdiff1d(np.arange(121),C)
seeds=[20261217,20261218,20261219]
def get(n):
 a=whitelist('fit');p=read('coords.csv');t=[]
 for i,r in enumerate(list(a.values())[:n]):
    u=template(D,r,a);q=p[76*i:76*i+76];assert {v['id'] for v in q}=={r['id']}
    t.extend(u[int(v['y'])-5:int(v['y'])+6,int(v['x'])-5:int(v['x'])+6] for v in q)
 t=(np.array(t).reshape(n*76,121).astype('f')/255).astype(float)
 x=t[:,O].copy();y=t[:,C].copy();t[:,C]=0;assert np.array_equal(x,t[:,O])
 return x,y
def mlp(x,y,U,seed,kind,epochs):
 rng=np.random.default_rng(seed)
 def init(a,b):return rng.uniform(-1,1,(a,b))*np.sqrt(6/(a+b))
 w=init(112,64);p=[w,np.zeros(64),init(64,9),np.zeros(9)]
 z=x
 if kind=='c':
    z=x@U.T;p[0]=U@w
    assert abs((z[:300]@p[0])-(x[:300]@w)).max()<1e-8
 m=[np.zeros_like(v) for v in p];v=[j.copy() for j in m];step=0;loss=[]
 for epoch in range(epochs):
    idx=rng.permutation(len(x));s=0
    for i in range(0,len(x),256):
        ix=idx[i:i+256];a=z[ix];h=np.maximum(a@p[0]+p[1],0);e=h@p[2]+p[3]-y[ix];s+=(e*e).sum()
        d=e*(2/e.size);dh=(d@p[2].T)*(h>0);step+=1
        for j,g in enumerate([a.T@dh,dh.sum(0),h.T@d,d.sum(0)]):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            p[j]-=.001*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    loss.append(dict(seed=seed,kind=kind,epoch=epoch+1,mse=s/y.size))
 return dict(w=p[0],b=p[1],w2=p[2],b2=p[3]),loss
def train(n):
 x,y=get(n);mu=x.mean(0);x-=mu
 t=now();w,b=ridge(x,y);base=now()-t
 t=now();dc=np.ones(112)/np.sqrt(112);u=dc.copy();u[0]-=1;q=(np.eye(112)-2*np.outer(u,u)/(u@u))[1:]
 U=np.vstack([dc,np.linalg.eigh(np.cov((x@q.T).T))[1][:,::-1].T@q]);assert abs(U@U.T-np.eye(112)).max()<1e-10
 basis=now()-t
 logs=[];stats=[]
 for name in ['a']+[k+str(i) for i in range(3) for k in 'bc']:
    t=now();k=name[0]
    if k=='a':model=dict(w=w,b=b)
    else:
        model,l=mlp(x,y,U,seeds[int(name[1])],k,30 if n==750 else 1);logs.extend(l)
        if k=='c':model['U']=U
    sec=base if k=='a' else now()-t+(basis if k=='c' else 0)
    model['mu']=mu
    if n==750:
        path=M/(name+'.npz');np.savez(path,**model);stats.append(dict(model=name,seconds=sec,bytes=path.stat().st_size,hash=sha(path.read_bytes())))
    else:
        from predict import score
        img=template(D,next(iter(whitelist('fit').values())),whitelist('fit')).astype('f')/255
        a=score(img,model,16);v=score(img,model,19);assert np.max(abs(a-v))<1e-8
    print(n,name,sec,flush=True)
 if n==750:write(R/'loss.csv',logs);write(R/'train.csv',stats)
if __name__=='__main__':train(5);train(750)
