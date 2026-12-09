"""Calibrate native residuals; execute the frozen historical registration and scanner."""
from pathlib import Path
import sys,csv,json,time,resource,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'adaptive_saab'))
import inference_new as scanner
from baseline import OLD,manifest,read,image,registration,crop,boxes,ridge
R=HERE/'results'
R.mkdir(exist_ok=True)
S=(7,11,13)
def save(name,rows):
    if rows:
        with (R/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def fit():
    from model import basis
    train=np.load(OLD/'results/synthetic_fit.npz')['images']
    normal=np.load(OLD/'results/synthetic_validation.npz')['images'][1]
    models={};cal={};checks=[];stats=[]
    for w in S:
        tick=time.process_time();x,y=crop(train[0],w),crop(train[3],w);q=crop(normal,w)
        old=np.load(OLD/f'results/model_{w}.npz');U,b=old['U'],old['b']
        fresh,bias=basis(x)
        assert np.allclose(abs(fresh@U.T),np.eye(w*w),atol=1e-6)
        models[w]={};d=w*w;I=np.eye(d)
        for prefix,P,B in [('B3',U,b),('B5',I,0.)]:
            z=y@P.T+B;W,c=ridge(z,x@P.T+B);key='saabA' if prefix=='B3' else 'pixelA'
            assert np.max(abs(W-old[key]))<1e-9
            K=P.T@(I-W);k=B@(I-W)-c if np.ndim(B) else -c
            r=q@K+k;cov=np.cov(r.T);ev,V=np.linalg.eigh(.9*cov+(.1*np.trace(cov)/d+1)*I)
            scal=np.std(r,axis=0,ddof=1)
            rob=np.diff(np.quantile(r,[.1,.9],axis=0),axis=0)[0]/2.5631
            for typ,ctr,T in [('raw',np.zeros(d),I),('a',r.mean(0),np.diag(1/np.maximum(1,scal))),('b',r.mean(0),(V/np.sqrt(ev))@V.T),('c',np.median(r,0),np.diag(1/np.maximum(1,rob)))]:
                n=('B1' if prefix=='B3' else 'B0') if typ=='raw' else prefix+typ
                kernel=K@T@P;intercept=(k-ctr)@T@P
                models[w][n]=(kernel,intercept)
                v=q@kernel+intercept
                exact=((r-ctr)@T)**2
                assert np.allclose((v*v).sum(1),exact.sum(1))
                cal[w,n]=max(1.,np.quantile(abs(v),.95))
                cal[w,'E'+n]=max(1e-10,np.quantile(np.sqrt(exact.mean(1)),.95))
            for j in range(d):stats.append(dict(w=w,space=prefix,channel=j,mean=r[:,j].mean(),sd=scal[j],robust_sd=rob[j],n=len(r)))
        for a,h in [('B0','B1'),('B3b','B5b')]:
            def val(n):A,c=models[w][n];return q@A+c
            err=np.max(abs(val(a)-val(h)));assert err<1e-7
            checks.append(dict(w=w,method=a,other=h,max_pixel_error=err,training_calibration_cpu_s=time.process_time()-tick))
        np.savez_compressed(R/f'model_{w}.npz',**{n+str(i):v for n,t in models[w].items() for i,v in enumerate(t)})
    save('identity',checks);save('channels',stats);save('normalization',[dict(w=w,name=n,factor=v) for (w,n),v in cal.items()])
    return models,cal
def project(model,x,q,xy,names):
    result={}
    for n in names:
        if n.startswith('E'):continue
        A,c=model[n];v=q@A+c;result[n]=v
        if 'E'+n in names:
            result['E'+n]=np.broadcast_to(np.sqrt(np.mean(v*v,1))[:,None],v.shape)
    return result
def fuse(maps,cal):
    out={f's{w}':maps[w]['B1'] for w in S};out.update(B0=maps[11]['B0'],B1=out['s11'])
    for n in maps[7]:
        if n=='B0':continue
        stack=np.stack([maps[w][n]/cal[w,n] for w in S])
        name={'B1':'B2','EB1':'EB2'}.get(n,n)
        out[name]=stack.mean(0)
        if n=='B1':out['B2max']=stack.max(0)
    return out
def main():
    ms,cal=fit();scanner.evaluate_patch=project;scanner.fused=fuse
    subset={w:list(ms[w])+['E'+n for n in ms[w] if n!='B0'] for w in S}
    timing=[];folder=R/'pred';folder.mkdir(exist_ok=True)
    for r in manifest:
        if r['role']=='fit':continue
        tick=time.process_time();t=image(r,'template');y=image(r,'image');a,v=registration(t,y);q,g=v['subpixel']
        reg=time.process_time()-tick
        pred,times=scanner.full(t,q,ms,cal,subset)
        names=list(pred)
        np.savez_compressed(folder/(r['id']+'.npz'),s=np.array([pred[n][0] for n in names]),o=[pred[n][1] for n in names],shift=[g['dx'],g['dy']])
        (folder/'names.json').write_text(json.dumps(names))
        timing.append(dict(id=r['id'],load_register_s=reg,extract_s=times[0],restore_s=times[1],merge_s=times[2],ram_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    save('timing',timing)
if __name__=='__main__':main()
