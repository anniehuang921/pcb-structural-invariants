"""One process per model; measurements include pair registration and complete scoring."""
import json,subprocess,sys,time,resource
import numpy as np
from run_saab import OUT,read,blocks,pcb,channels,save
from model import reconstruct,projected
def worker(method):
    model=np.load(OUT/'model.npz');W,b=model['W'],model['b'];times=[]
    for r in [r for r in read(OUT/'manifest.csv') if r['role']=='test']:
        t,y=pcb.inputs(r);start=time.process_time()
        _,v=pcb.registration(t,y);q=v['subpixel'][0]
        if method=='O':s=channels(t,q)[0]
        elif method.startswith('B'):
            d=int(method[1:]);s=channels(reconstruct(t,W,b,d)[0],reconstruct(q,W,b,d)[0])[0]
        else:
            z=(blocks(q)-blocks(t))@W.T
            if method=='A1':s=np.linalg.norm(z,axis=1)/11
            elif method=='A2':s=np.linalg.norm(z/model['sd'],axis=1)/11
            else:s=(projected(z,model['geometry'])/model['geometry_scale']).max(1)
        assert np.isfinite(s).all()
        times.append(time.process_time()-start)
    return dict(method=method,median_cpu_ms=1000*np.median(times),peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))
if __name__=='__main__':
    if len(sys.argv)>2:print(json.dumps(worker(sys.argv[2])))
    else:save('benchmark',[json.loads(subprocess.check_output([sys.executable,__file__,sys.argv[1],m])) for m in ('O','B121','B64','B32','A1','A2','C4')])
