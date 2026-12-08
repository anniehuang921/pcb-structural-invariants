"""Dedicated per-method processes; include decoded query, registration, tiling and center extraction."""
import json,resource,subprocess,sys,time
import numpy as np
from features import paths,width,scores
from run import pcb,PARENT,OUT,read,save,risk,centers
def measure(method):
    rule=next(r for r in read(OUT/'thresholds.csv') if r['w']=='11' and r['policy']=='subpixel')
    tau=np.array([float(rule[k]) for k in ('H1','H2','H3','RMS')]);times=[]
    n=0
    for r in read(PARENT/'results/manifest.csv'):
        if r['role']!='test':continue
        start=time.process_time();t,y=pcb.inputs(r);_,v=pcb.registration(t,y)
        x=pcb.tiles(t,11);q=pcb.tiles(v['subpixel'][0],11)
        if method=='M1':keep=(paths(x>=128)&~paths(q>=128)).mean(1)>tau[0]
        elif method=='M2':keep=width(x>=128,q>=128)[0]>tau[1]
        elif method=='M3':
            a=x.astype('float32');b=q.astype('float32')
            a-=a.mean((1,2),keepdims=True);b-=b.mean((1,2),keepdims=True)
            ea=(a*a).sum((1,2));eb=(b*b).sum((1,2));den=np.sqrt(ea*eb)
            corr=np.divide((a*b).sum((1,2)),den,out=np.zeros_like(den),where=den>0)
            corr[(ea==0)&(eb==0)]=1;keep=(1-np.clip(corr,-1,1))>tau[2]
        elif method=='RMS_center':keep=np.sqrt(np.mean((x.astype('float32')-q)**2,(1,2)))>tau[3]
        else:
            s,_=scores(x,q);a=s[:,:3]>tau[:3]
            if method=='M7':a=np.repeat(a[:,:1],3,axis=1)
            keep=a.sum(1)>={'M4':1,'M5':2,'M6':3,'M7':2}[method]
        n+=len(centers(t,11)[keep]);times.append(time.process_time()-start)
    expected=next(int(r['alerts']) for r in read(OUT/'summary.csv') if r['w']=='11' and r['policy']=='subpixel' and r['role']=='test' and r['method']==method)
    assert n==expected
    return dict(method=method,n=len(times),median_cpu_ms=1000*np.median(times),peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))
if __name__=='__main__':
    if len(sys.argv)>2:print(json.dumps(measure(sys.argv[2])))
    else:save('cpu',[json.loads(subprocess.check_output([sys.executable,__file__,sys.argv[1],m])) for m in ['M1','M2','M3','M4','M5','M6','M7','RMS_center']])
