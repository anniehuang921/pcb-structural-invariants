"""Fresh interpreter per detector. Time common registration, decode and whole-image scoring."""
import subprocess,sys,csv,json,platform,resource,time
import numpy as np
import pcb
from field import tolerance,checks,make_index,key
from synthetic import emit

def measure(method):
    w=11;pol='subpixel'
    rows=list(csv.DictReader((pcb.OUT/'manifest.csv').open()))
    states=[]
    for r in rows:
        if r['role']!='fit':continue
        t,y=pcb.inputs(r);_,m=pcb.registration(t,y)
        states.extend(checks(pcb.tiles(m[pol][0].astype(int)-t,w),finite=False))
    bank=tolerance(np.asarray(states),8);entry=None
    if method!='diff':
        layout=method.split('_')[1];finite=method.startswith('gf')
        normals=[v[:w] if layout=='rows' else np.tile(v[:w],2) if layout=='repeat' else v for v in bank]
        norm={key(v%257 if finite else v):v%257 if finite else v for v in normals}
        entry=make_index(w,layout,finite,list(norm.values()),pcb.AMPS,True)
    elapsed=[];cpu=[]
    for r in rows:
        if r['role']!='test':continue
        start=time.perf_counter();tick=time.process_time()
        t,y=pcb.inputs(r);_,m=pcb.registration(t,y)
        pcb.predictions(t,m[pol][0],w,method,entry)
        elapsed.append(time.perf_counter()-start);cpu.append(time.process_time()-tick)
    return dict(method=method,n=len(cpu),wall_ms=1000*np.median(elapsed),cpu_ms=1000*np.median(cpu),
                peak_process_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))
if __name__=='__main__':
    if len(sys.argv)>2: print(json.dumps(measure(sys.argv[2])))
    else:
        emit('cpu.csv',[json.loads(subprocess.check_output([sys.executable,__file__,sys.argv[1],m])) for m in pcb.METHODS])
