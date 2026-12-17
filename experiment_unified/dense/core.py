from preprocess import *
import os,ctypes as ct,csv,sys,time,resource,functools
from numpy.lib.stride_tricks import sliding_window_view as sw
D=Path(os.environ['PCB']);R=Path('results');M=Path('models');H=Path(os.environ['CACHE'])
L=ct.CDLL('./ops.so'); V=lambda a:ct.c_void_p(a.ctypes.data)
roi=np.s_[12:628,12:628]
now=time.perf_counter
def write(p,rows):
 with open(p,'w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def nms(a,limit=-np.inf,r=11):
 f=np.asarray(a).ravel();w=a.shape[0];assert len(f)==w*w and np.isfinite(f).all()
 ix=np.flatnonzero(f>=limit); order=ix[np.argsort(-f[ix],kind='stable')].astype('i')
 out=np.empty_like(order);mask=np.zeros(len(f),'B')
 n=L.keep(V(order),len(order),V(out),w,r,V(mask))
 return out[:n].copy()
@functools.lru_cache(None)
def count(s,st):
 b=np.zeros(640);h=s//2
 for j in range(6,634,st):b[j-h:j+h+1]+=1
 a=np.outer(b,b)[roi];assert a.min()>0
 return a
def blocks(a,s,st):
 h=s//2
 return sw(a,(s,s))[6-h:634-h:st,6-h:634-h:st].reshape(-1,s*s).astype(float)
def back(r,s,st=4,mode=0):
 a=np.zeros((640,640));v=np.ascontiguousarray(r,dtype=float);n=len(range(6,634,st))
 assert v.shape==(n*n,s*s)
 L.back(V(v),s,n,st,V(a),mode)
 z=a[roi]/count(s,st)
 return np.sqrt(z) if mode==2 else abs(z)
def train_data(n):
 allow=whitelist('fit');rng=np.random.default_rng(20261214);xs=[];ts=[];meta=[]
 for rec in list(allow.values())[:n]:
    a=template(D,rec,allow);p=fixed();z=sw(a,(13,13))[p[:,1]-6,p[:,0]-6]
    edge=np.ptp(z,axis=(1,2))>=128
    e,b=[rng.permutation(np.flatnonzero(edge==v)) for v in [True,False]]
    ids=np.r_[e[:max(38,76-len(b))],b[:max(38,76-len(e))]];assert len(ids)==76
    x,y=p[ids].T;dx,dy=rng.integers(-2,3,(2,76));br=rng.choice([-4,0,4],76)
    t=sw(a,(13,13))[y-6-dy,x-6-dx].astype(int)+br[:,None,None]
    xs.append(z[ids]);ts.append(t.clip(0,255))
    meta.extend(dict(id=rec['id'],x=i,y=j,dx=u,dy=v,brightness=w,edge=int(k)) for i,j,u,v,w,k in zip(x,y,dx,dy,br,edge[ids]))
 if n==750:write(R/'corruption.csv',meta)
 return [(np.vstack(m).astype('f')/255).astype(float) for m in [xs,ts]]
def ridge(t,x):
 a=t.mean(0);b=x.mean(0);u=t-a
 W=np.linalg.solve(u.T@u+len(t)*4/255**2*np.eye(u.shape[1]),u.T@(x-b))
 return W,b-a@W
def fit(data,s,save=True):
 h=s//2;d=s*s;x,t=[z[:,6-h:7+h,6-h:7+h].reshape(-1,d) for z in data]
 tic=now();A,c=ridge(t,x);cost=now()-tic
 tic=now();dc=np.ones(d)/s;v=dc.copy();v[0]-=1
 q=(np.eye(d)-2*np.outer(v,v)/(v@v))[1:];a=x@q.T
 _,e=np.linalg.eigh(np.cov(a.T));U=np.vstack((dc,e[:,::-1].T@q));b=np.r_[0,np.full(d-1,2*s)]-U@(a.mean(0)@q)
 W,k=ridge(t@U.T+b,x@U.T+b);cost2=now()-tic
 m=dict(U=U,b=b,W=W,k=k);pix=dict(A=A,c=c)
 if save:
    np.savez(M/f'pixel{s}.npz',**pix);np.savez(M/f'saab{s}.npz',**m)
 out=t@A+c;alt=predict(t,m)
 err=dict(n=len(x),s=s,orth=abs(U.T@U-np.eye(d)).max(),inverse=abs(((x@U.T+b)-b)@U-x).max(),norm=abs(np.linalg.norm((t-x)@U.T,axis=1)-np.linalg.norm(t-x,axis=1)).max(),pred=abs(out-alt).max(),train_mse=np.mean((out-x)**2),pixel_sec=cost,saab_sec=cost2,basis=sha(U.tobytes()))
 print(err,flush=True);assert max(err[i] for i in ('orth','inverse','norm'))<=1e-10 and err['pred']<=1e-8
 return pix,m,err
def predict(t,m):
 if 'A' in m:return t@m['A']+m['c']
 U,b=m['U'],m['b'];return (((t@U.T+b)@m['W']+m['k'])-b)@U
def check():
 for s in [7,11,13]:
    a=count(s,4);print('coverage',s,a.min(),a.max(),a.mean())
    y=np.random.default_rng(s).random((640,640));assert np.allclose(back(blocks(y,s,4),s),y[roi])
 for st in [11,5,4,2,1]:assert count(11,st).min()>0
 a=np.zeros((32,32));a[0,0]=3;a[0,11]=2;a[0,12]=1
 assert nms(a,1).tolist()==[0,12]
 for seed in range(8):
    a=np.random.default_rng(seed).integers(0,5,(32,32));p=[]
    for j in np.argsort(-a.ravel(),kind='stable'):
        if all((j//32-i//32)**2+(j%32-i%32)**2>121 for i in p):p.append(j)
    assert nms(a).tolist()==p
 print('NMS and backprojection passed')
if __name__=='__main__':
 check();rows=[]
 for n in [5,750]:
    start=now();data=train_data(n);prep=now()-start
    m,l,e=fit(data,11,n==750);e['prep_sec']=prep;rows.append(e)
    for r in list(whitelist('fit').values())[:5]:
        a=template(D,r,whitelist('fit'));y=np.roll(a,1,axis=0).astype('f')/255;t=blocks(y,11,4)
        maps=[back(t-predict(t,p),11) for p in (m,l)]
        diff=abs(maps[0]-maps[1]).max();assert diff<1e-8
        print(r['id'],diff,flush=True)
    e['peak_MiB']=resource.getrusage(0).ru_maxrss/2**20
 write(R/'equivalence.csv',rows)
