from stage1 import *
from infer import pair
old=Path('../dense');sizes=[7,11,13];names=['S7','S11','S13','A3','Max','Med','Min','Joint']
mods=[dict(np.load(old/'models'/f'saab{s}.npz')) for s in sizes]
q=[json.loads((old/'results'/f'p95_{s}.json').read_text())[0] for s in sizes]
def base(y):
 z=[]
 for s,m,c in zip(sizes,mods,q):
    a=blocks(y,s,4);z.append(back(a-predict(a,m),s)/c)
 return z
def fuse(z,mu,P):
 a,b,c=z;lo=np.minimum(a,b);hi=np.maximum(a,b)
 m=np.maximum(lo,np.minimum(hi,c));h=np.maximum(hi,c);l=np.minimum(lo,c)
 x,y,t=[np.maximum(e-u,0) for e,u in zip(z,mu)]
 v=x*(x*P[0,0]+y*(2*P[0,1])+t*(2*P[0,2]))+y*(y*P[1,1]+t*(2*P[1,2]))+t*t*P[2,2]
 return z+[sum(z)/3,h,m,l,np.sqrt(np.maximum(v,0))]
def setup():
 assert sha(Path('../protocol/manifest.csv').read_bytes())==cfg['manifest']
 assert len(whitelist('fit'))==750 and len(whitelist('cal'))==188 and not set(whitelist('fit'))&set(whitelist('cal'))
 rows=read(old/'inference.csv');assert len(rows)==461
 for r in rows[:2]:
    _,y=pair(r);z=base(y)
    for n,a in zip(names,z+[sum(z)/3]):
        path=H/f"{n}_{r['id']}.npy"
        if path.exists():assert np.array_equal(a,np.load(path))
 l=[];ref=read(old/'results/normal.csv')
 for i,(meta,x,y) in enumerate(stream()):
    assert all(str(v)==ref[i][k] for k,v in meta.items())
    if i%25==(i//25)%25:l.append(np.stack([a[8::16,8::16].ravel() for a in base(y)],axis=1))
 assert len(l)==188
 v=np.vstack(l);mu=v.mean(0);cov=np.cov(v.T);P=np.linalg.inv(.9*cov+.1*np.eye(3)*cov.trace()/3)
 np.savez(R/'joint.npz',mu=mu,P=P,cov=cov,corr=np.corrcoef(v.T));print(mu,np.corrcoef(v.T))
def run(j,B):
 m=dict(np.load(R/'joint.npz'));f=lambda z:fuse(z,m['mu'],m['P'])
 top={n:np.array([]) for n in names};t=now()
 for i,(r,x,y) in enumerate(stream()):
    if i%B!=j:continue
    for n,a in zip(names,f(base(y))):top[n]=update(top[n],a,2351)
    if i% (100*B)==j:print(i,now()-t,flush=True)
 np.savez(R/f'pool{j}.npz',**top)
 for i,r in enumerate(read(old/'inference.csv')):
    if i%B!=j:continue
    _,y=pair(r);out={};folder=R/'f'/r['role'];folder.mkdir(exist_ok=True,parents=True)
    with np.load(old/'results/s2'/r['role']/(r['id']+'.npz')) as ref:
        for n,a in zip(names,f(base(y))):
            ix=nms(a);out[n+'i']=ix;out[n+'s']=a.ravel()[ix]
            if n in names[:4]:
                for k in 'is':assert np.array_equal(ref[n+k],out[n+k]),(n,k,r['id'])
    np.savez(folder/(r['id']+'.npz'),**out)
 print('ok',now()-t)
def merge(B):
 v=[dict(np.load(R/f'pool{j}.npz')) for j in range(B)]
 q={n:float(np.nextafter(np.sort(np.concatenate([z[n] for z in v]))[-2351],np.inf)) for n in names}
 print(q);ref=json.loads((old/'results/normal2.json').read_text())
 assert all(q[n]==ref[n] for n in names[:4])
 assert len(list((R/'f').glob('*/*.npz')))==461
 (R/'normal.json').write_text(json.dumps(q))
if __name__=='__main__':
 if sys.argv[1]=='init':setup()
 elif sys.argv[1]=='merge':merge(int(sys.argv[2]))
 else:run(*map(int,sys.argv[1:]))
