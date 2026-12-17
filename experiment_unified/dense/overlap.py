from stage1 import *
from infer import pair
on=['O11','O5','O4','O2','O1','Abs','RMS']
def compile_model():
 m=load()[1];U,b,W,k=[m[t] for t in ['U','b','W','k']]
 B=U.T@W@U;c=(b@W+k-b)@U
 kernel=np.zeros((21,21))
 for j,v in enumerate(np.eye(121)-B.T):
    y,x=divmod(j,11);kernel[10-y:21-y,10-x:21-x]+=v.reshape(11,11)/121
 a=np.zeros((640,640));a[:21,:21]=kernel[::-1,::-1]
 return B,c,np.fft.rfft2(a)
def allmaps(y,m,check=False):
 B,c,K=m
 for st in [11,5,4,2]:
    a=blocks(y,11,st);r=a-(a@B+c)
    if st==4:extra=[back(r,11,4,k) for k in (1,2)]
    yield back(r,11,st)
 v=np.abs(np.fft.irfft2(np.fft.rfft2(y.astype(float))*K)[22:638,22:638]-c.mean())
 if check:
    a=blocks(y,11,1);err=abs(v-back(a-(a@B+c),11,1)).max()
    print('stride1 direct-vs-FFT',err,flush=True);assert err<1e-8
 yield v
 yield from extra
def infer_o(role):
 m=compile_model();folder=R/'o'/role;folder.mkdir(exist_ok=True,parents=True);rows=[];start=now()
 for ii,row in enumerate(r for r in read('inference.csv') if r['role']==role):
    i=row['id'];t=dict(id=i);x,y=pair(row);out={};tic=now()
    for n,a in zip(on,allmaps(y,m)):
        j=nms(a);out[n+'i']=j;out[n+'s']=a.ravel()[j]
        t[n]=(now()-tic)*1e3;tic=now()
        if n=='O4':
            t['maxerr']=abs(np.load(H/f'A2_{i}.npy')-a).max();assert t['maxerr']<1e-8
    np.savez(folder/(i+'.npz'),**out);rows.append(t)
    if ii%50==0:print(ii,now()-start,flush=True)
 write(folder/'timing.csv',rows)
def cal(j,p):
 m=compile_model();top={n:np.array([]) for n in on};start=now()
 for i,(r,x,y) in enumerate(stream()):
    if i%p!=j:continue
    for n,a in zip(on,allmaps(y,m)):top[n]=update(top[n],a,2351)
    if i%(p*150)==j:print(i,now()-start,flush=True)
 np.savez(R/f'otop{j}.npz',**top)
if __name__=='__main__':
 if sys.argv[1]=='check':
    list(allmaps(next(stream())[2],compile_model(),True))
 elif sys.argv[1]=='cal':cal(int(sys.argv[2]),int(sys.argv[3]))
 elif sys.argv[1]=='merge':
    c={n:np.nextafter(np.sort(np.concatenate([np.load(R/f'otop{j}.npz')[n] for j in range(int(sys.argv[2]))]))[-2351],np.inf) for n in on}
    (R/'normal_o.json').write_text(json.dumps(c,indent=2))
 else:infer_o(sys.argv[1])
