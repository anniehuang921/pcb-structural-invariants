from inference_new import *
import subprocess,platform
from synth_eval import rankmetrics
def subset(name):
    src={'M0':'globalbase','M1a':'M1a','M1b':'M1b','M1c':'M1c','M2a':'twobase','M2b':'fourbase','M2c':'fourbase','M2pix':'pixelsbase','multi_global':'globalbase'}[name]
    return {w:[src] for w in (SCALES if name in ('M2c','M2pix','multi_global') else [11])}
def bundle(w,n):
    # Only serialized deployment parameters. Fold linear bases into pixel affine matrices.
    with np.load(R/f'model{w}.npz') as f:
        if n.startswith('M1'):
            out={k:f[k] for k in ['U','b','mean','tau','alpha','shared',n+'base_W',n+'base_c']}
        else:
            out={};keys=[n] if n=='globalbase' else [n+str(i) for i in range(2 if n=='twobase' else 4)]
            for k in keys:
                a=f[k+'_W'];c=f[k+'_c']
                if n=='pixelsbase':out[k]=(np.eye(len(c))-a,-c)
                else:
                    U=f['U'];b=f['b'];out[k]=(np.eye(len(c))-U.T@a@U,(b-b@a-c)@U)
    return out
def bench(name):
    sub=subset(name);ms={w:bundle(w,n[0]) for w,n in sub.items()}
    size=sum(sum(a.nbytes for a in v) if isinstance(v,tuple) else v.nbytes for m in ms.values() for v in m.values())
    cal={(int(r['w']),r['name']):float(r['scale']) for r in read(R/'scale_cal.csv')}
    ts=[]
    for r in [r for r in manifest if r['role']=='test'][::8]:
        tick=time.process_time();t=image(r,'template');y=image(r,'image');io=time.process_time()-tick
        tick=time.process_time();_,v=registration(t,y);reg=time.process_time()-tick
        _,cost=full(t,v['subpixel'][0],ms,cal,sub);ts.append([io,reg,*cost,reg+sum(cost)])
    med=np.median(ts,axis=0)*1000
    return dict(method=name,images=len(ts),weight_bytes=size,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576,**dict(zip(['io_ms','reg_ms','extract_ms','transform_restore_ms','aggregate_ms','inference_ms'],med)))
def run():
    save('bench',[json.loads(subprocess.check_output([sys.executable,__file__,n])) for n in ('M0','M1a','M1b','M1c','M2a','M2b','M2c','M2pix','multi_global')])
    ms={w:load(w) for w in SCALES};cal=calibrate(ms)
    tau={r['method']:float(r['tau']) for r in read(R/'metrics.csv') if r['op']=='locked'}
    chosen=[]
    for g in sorted({r['group'] for r in manifest if r['role']=='test'}):chosen+=sorted([r for r in manifest if r['role']=='test' and r['group']==g],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:2]
    rows=[]
    for r in chosen:
        t=image(r,'template')
        for kind in (-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14):
            y=t if kind==-1 else perturb(t,kind,np.random.default_rng(int(r['id'])+kind))[0]
            _,v=registration(t,y);q,g=v['subpixel']
            out,_=full(t,q,ms,cal,{7:['fourbase'],11:['fourbase','M1c','globalbase'],13:['fourbase']})
            for n in ('M0','M1c','M2b','M2c'):rows.append(dict(id=r['id'],kind=kind,method=n,accepted=g['accepted'],alerts=(out[n][0]>=tau[n]).sum(),peak=out[n][0].max()))
    save('stress',rows)
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(bench(sys.argv[1])))
    else:run()
