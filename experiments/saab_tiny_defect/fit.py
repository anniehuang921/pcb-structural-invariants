import time, resource
from data import *
from restoration import train
from synth_eval import evaluate
audit();times=[]
arrays={};metadata={}
for j,(role,key) in enumerate([('fit','patches_per_fit'),('validation','patches_per_validation'),('test','patches_per_test')]):
    arrays[role],metadata[role]=generate(role,cfg[key],cfg['seed']+j)
for w in cfg['scales']:
    tick=time.process_time();m,inv,err=train(arrays['fit'],w,metadata['fit'])
    times.append(dict(w=w,train_cpu_s=time.process_time()-tick,inverse_max=inv,equivalence_max=err,model_bytes=(R/f'model_{w}.npz').stat().st_size,peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    if w==11:evaluate(m,arrays['validation'],arrays['test'],metadata['test'])
save('fit',times)
