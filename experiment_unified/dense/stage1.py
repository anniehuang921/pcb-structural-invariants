from core import *
names=['A0','A0m','A1','A2']
def load(s=11):return [dict(np.load(M/f'{k}{s}.npz')) for k in ('pixel','saab')]
def maps(x,y,ms,times,fast=False):
 st=now();u=abs(x-y);times['A0']=now()-st;yield u[roi]
 st=now()
 if fast:
    # exact median via C
    b=np.empty((616,616),'f');L.med(V(u),V(b))
 else:b=np.median(sw(u,(3,3))[11:627,11:627],axis=(2,3))
 times['A0m']=now()-st+times['A0'];yield b
 st=now();a=blocks(y,11,4);times['patch']=now()-st
 for name,m in zip(names[2:],ms):
    st=now();r=a-predict(a,m);times[name+'predict']=now()-st
    st=now();v=back(r,11);times[name+'back']=now()-st;times[name]=times['patch']+times[name+'predict']+times[name+'back']
    yield v
def stream():
 rng=np.random.default_rng(20261215);allow=whitelist('cal')
 for rec in allow.values():
    a=template(D,rec,allow);x=a.astype('f')/255;p=np.pad(a.astype('i2'),2,mode='reflect')
    for dx in range(-2,3):
        for dy in range(-2,3):
            b=int(rng.choice([-4,0,4]));y=(p[2-dy:642-dy,2-dx:642-dx]+b).clip(0,255).astype('f')/255
            yield dict(id=rec['id'],dx=dx,dy=dy,brightness=b),x,y
def update(top,a,k):
 # kth largest cannot decrease. Points below previous kth cannot suppress higher ones.
 cutoff=top.min() if len(top)==k else -np.inf
 if a.max()<=cutoff:return top
 idx=nms(a,np.nextafter(float(cutoff),np.inf)) if np.isfinite(cutoff) else nms(a)
 b=np.r_[top,a.ravel()[idx].astype(float)]
 return np.partition(b,-k)[-k:] if len(b)>k else b
def calibrate():
 ms=load();top={n:np.array([]) for n in names};out=[];start=now()
 for i,(meta,x,y) in enumerate(stream()):
    times={};buf=list(maps(x,y,ms,times,True))
    if i==0:assert np.array_equal(buf[1],list(maps(x,y,ms,{}))[1])
    for n,a in zip(names,buf):
        top[n]=update(top[n],a,2351);meta[n]=a.max()
    meta['error']=abs(buf[2]-buf[3]).max();assert meta['error']<=1e-8
    out.append(meta)
    if i%250==0:print(i,round(now()-start,2),flush=True)
 assert len(out)==4700
 write(R/'normal.csv',out);np.savez(R/'cal_top.npz',**top)
 (R/'normal.json').write_text(json.dumps({n:float(np.nextafter(t.min(),np.inf)) for n,t in top.items()},indent=2))
 print(now()-start)
if __name__=='__main__':calibrate()
