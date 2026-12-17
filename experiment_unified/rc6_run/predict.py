from core import *
from train import C,O
def score(y,m,bs=16,detail=False):
 a=np.zeros((640,640));s=0
 w,b=m['w'],m['b']
 if 'U' in m:w=m['U'].T@w
 b=b-m['mu']@w
 for i in range(6,634,bs):
    j=min(i+bs,634);p=sw(y[i-5:j+5,1:639],(11,11)).reshape(-1,121)
    x=np.ascontiguousarray(p[:,O],dtype=float);h=x@w+b
    if 'w2' in m:h=np.maximum(h,0)@m['w2']+m['b2']
    r=p[:,C]-h
    if detail:s+=(r*r).sum()
    r=r.reshape(j-i,628,9)
    for k in range(9):
        t=k//3-1;u=k%3-1;a[i+t:j+t,6+u:634+u]+=r[:,:,k]
 a=np.abs(a/9)
 return (a,s/(628**2*9)) if detail else a
def run(n):
 from stage1 import stream
 path=M/(n+'.npz')
 assert sha(path.read_bytes())==next(r['hash'] for r in read(R/'train.csv') if r['model']==n)
 m=dict(np.load(path));cal=[];clean=[];pool=np.array([]);ref=read('../dense/results/normal.csv')
 start=now()
 for idx,(meta,x,y) in enumerate(stream()):
    assert all(str(v)==ref[idx][k] for k,v in meta.items())
    if idx%25==0:cache={}
    b=meta['brightness'];dx=meta['dx'];dy=meta['dy']
    if b not in cache:
        im=np.clip(np.rint(x*255)+b,0,255).astype('f')/255
        cache[b],mse=score(im,m,detail=True)
        if b==0:clean.append(dict(id=meta['id'],mse=mse))
    a=cache[b][12-dy:628-dy,12-dx:628-dx]
    if idx in [0,13,24]:
        error=abs(a-score(y,m)[roi]).max();print('shift check',idx,error);assert error<1e-8
    lim=pool.min() if len(pool)==2351 else -np.inf
    vals=a.ravel()[nms(a,lim)] if a.max()>=lim else np.array([])
    pool=np.concatenate([pool,vals])
    if len(pool)>2351:pool=np.partition(pool,-2351)[-2351:]
    cal.append((meta,vals))
    if idx%1000==0:print(idx,now()-start)
 assert len(clean)==188 and len(cal)==4700
 tau=np.nextafter(pool.min(),np.inf)
 write(R/(n+'cal.csv'),[dict(**meta,alerts=(vals>=tau).sum()) for meta,vals in cal])
 print('tau',tau,now()-start)
 write(R/(n+'clean.csv'),clean)
 (R/(n+'tau.txt')).write_text(str(float(tau)))
 times=[]
 for i,row in enumerate(read('inputs.csv')):
    tick=now();y,_=decode(D/row['query']);assert sha(y.tobytes())==row['query_hash']
    y=y.astype('f')/255;t=now();a=score(y,m)[roi].copy();u=now();ix=nms(a);v=now()
    times.append(dict(id=row['id'],decode=t-tick,model=u-t,nms=v-u,ms=(v-tick)*1000))
    folder=R/n/row['role'];folder.mkdir(parents=True,exist_ok=True)
    np.save(H/(n+'_'+row['id']+'.npy'),a)
    np.savez(folder/(row['id']+'.npz'),**{n+'i':ix,n+'s':a.ravel()[ix]})
    if i%100==0:print(n,i,now()-start)
 write(R/(n+'time.csv'),times)
 print('peak',resource.getrusage(0).ru_maxrss/2**20)
if __name__=='__main__':run(sys.argv[1])
