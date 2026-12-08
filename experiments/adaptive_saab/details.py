from extra import *
from collections import Counter
def main():
    info=[];ms={w:load(w) for w in SCALES};sel=[r for r in manifest if r['role']=='test'][::8]
    for name in ('M0','M1c','M2b','M2c','multi_global'):
        samples=[]
        for r in sel:
            mstats=np.zeros(3)
            t=image(r,'template');q=image(r,'image')
            for w,nlist in subset(name).items():
                m=ms[w];n=nlist[0];pad=max(0,w//2-5);off=5+pad-w//2
                bx=lambda a:windows(np.pad(a,pad,mode='edge'),(w,w))[off::4,off::4][:158,:158].reshape(-1,w*w).astype(float)
                x,y=bx(t),bx(q)
                tick=time.process_time()
                if n=='M1c':
                    z=y@m['U'].T+m['b'];u=phi(z,m,n);mstats[0]+=time.process_time()-tick;tick=time.process_time()
                    pred=u@m['M1cbase_W']+m['M1cbase_c'];mstats[1]+=time.process_time()-tick;tick=time.process_time();a=(z-pred)@m['U']
                    mstats[2]+=time.process_time()-tick
                elif n=='globalbase':
                    a,c=m[n];tick=time.process_time();v=y@a+c;mstats[1]+=time.process_time()-tick
                else:
                    g=gate(x);mstats[0]+=time.process_time()-tick;tick=time.process_time();v=np.empty_like(y)
                    for j in np.unique(g):
                        ix=g==j;a,c=m[n+str(j)];v[ix]=y[ix]@a+c
                    mstats[1]+=time.process_time()-tick
            samples.append(mstats)
        val=np.median(samples,axis=0)*1000
        info.append(dict(method=name,encode_or_gate_ms=val[0],recover_or_compiled_residual_ms=val[1],inverse_ms=val[2]))
    save('microbench',info)
    z=read(R/'bench.csv')
    if not any(r['method']=='multi_global' for r in z):save('bench',z+[json.loads(subprocess.check_output([sys.executable,str(D/'extra.py'),'multi_global']))])
    # Template orientation proxy: two-dimensional tensor, not a graph-topology label.
    rows=[];folder=R/'pred';names=json.loads((folder/'names.json').read_text());metrics=read(R/'metrics.csv')
    for r in [j for j in manifest if j['role']=='test']:
        t=image(r,'template');b=boxes(r);d=np.load(folder/(r['id']+'.npz'))
        for n in ('M0','M1c','M2b','M2c','multi_globalbase'):
            k=names.index(n);tau=float(next(a['tau'] for a in metrics if a['method']==n and a['op']=='locked'))
            ii=np.flatnonzero(d['s'][k]>=tau)
            if not len(ii):continue
            pos=coordinates(d['o'][k],np.zeros(2))[ii].astype(int);edges=adjacency(pos+d['shift'],b)
            patches=np.array([t[y-5:y+6,x-5:x+6] for x,y in pos]).astype(float);g=gate(patches.reshape(-1,121))
            gy,gx=np.gradient(patches,axis=(1,2));a=(gx*gx).mean((1,2));c=(gy*gy).mean((1,2));cross=(gy*gx).mean((1,2));conf=np.hypot(a-c,2*cross)/(a+c+1e-8);direction=.5*np.degrees(np.arctan2(2*cross,a-c))
            for j,index in enumerate(ii):rows.append(dict(id=r['id'],group=r['group'],method=n,gate_at_alarm=g[j],bright_phase=int(patches[j,5,5]>=128),gradient_axis_deg=direction[j],coherence=conf[j],inside=int(j in edges),index=index))
    save('alarm_context',rows)
if __name__=='__main__':main()
