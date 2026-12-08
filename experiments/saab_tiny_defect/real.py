import time,resource
from data import *
from inference import infer
def run(w):
    model=dict(np.load(R/f'model_{w}.npz'));folder=R/f'pred_{w}';folder.mkdir(exist_ok=True);timing=[];regs=[]
    for row in manifest:
        if row['role']=='fit':continue
        ident=row['id'];t=image(row,'template');rng=np.random.default_rng(int(ident))
        if row['role']=='validation':
            y,_=perturb(t,int(ident)%15,rng)
        else:y=image(row,'image')
        tick=time.process_time();_,v=registration(t,y);q,g=v['subpixel'];regtime=time.process_time()-tick
        tick=time.process_time();out,_,feat=infer(t,q,model,w,limited=w!=11)
        sec=time.process_time()-tick
        names=list(out);np.savez_compressed(folder/(ident+'.npz'),scores=np.array([out[n][0] for n in names]),offsets=np.array([out[n][1] for n in names]),shift=[g['dx'],g['dy']])
        regs.append(dict(id=ident,**g))
        timing.append(dict(id=ident,role=row['role'],w=w,scoring_cpu_s=sec,registration_cpu_s=regtime,full_feature_bytes=feat,peak_process_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    save('cost_'+str(w),timing);save('registration_'+str(w),regs)
    (folder/'methods.json').write_text(json.dumps(names))
if __name__=='__main__':
    for w in cfg['scales']:
        print('scale',w,flush=True);run(w)
