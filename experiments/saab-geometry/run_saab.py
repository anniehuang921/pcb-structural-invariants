import csv,json,hashlib,sys,time,resource
from pathlib import Path
import numpy as np
from model import basis,reconstruct,geometry,projected,synth
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'six-checks'))
from checks import channels,pcb,centers
from run import read,PARENT
OUT=HERE/'results'
def save(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def blocks(t):return pcb.tiles(t,11).reshape(-1,121).astype(float)
def sha(s):return hashlib.sha256(s).hexdigest()
def rows():
    rr=read(PARENT/'results/manifest.csv')
    used={r['id'] for r in rr}|{r['id'] for r in json.loads((HERE.parent/'deeppcb-recheck/source_bundle/prior/sample.json').read_text())}
    seen={r['template_sha256'] for r in rr}
    count=0
    for line in sorted((pcb.ROOT/'PCBData/test.txt').read_text().splitlines(),key=lambda l:sha(l.encode())):
        img,ann=line.split();base=img[:-4];uid=Path(base).name
        if not base.startswith('group20085/') or uid in used:continue
        template=base+'_temp.jpg';digest=sha(pcb.read(template).tobytes())
        if digest in seen:continue
        seen.add(digest);rr.append(dict(id=uid,group='group20085',split='official_test',template=template,image=base+'_test.jpg',annotation=ann,role='extra',template_sha256=digest,decoded_sha256=sha(pcb.read(base+'_test.jpg').tobytes())))
        count+=1
        if count==24:break
    return rr
def main():
    rr=rows();save('manifest',rr)
    rng=np.random.default_rng(518);fit=[];diff=[]
    for r in rr:
        if r['role']!='fit':continue
        t,y=pcb.inputs(r);_,v=pcb.registration(t,y);q=v['subpixel'][0]
        idx=rng.choice(len(blocks(t)),512,replace=False)
        fit.extend(blocks(t)[idx]);diff.extend((blocks(q)-blocks(t))[idx])
    W,b=basis(np.array(fit));dz=np.array(diff)@W.T
    sd=np.sqrt(np.mean(dz**2,axis=0)+1)
    assert np.max(abs(W@W.T-np.eye(121)))<1e-10
    # First gate before fitting any geometry model.
    data={};audit=[];timing=[];reg=[];gt={};xy={};maps={}
    hist=np.load(HERE.parent/'six-checks/results/primary_scores.npz')
    for r in rr:
        if r['role']=='fit':continue
        uid=r['id'];t=pcb.read(r['template']);y=pcb.read(r['image']) if r['role'] in ('extra','test') else pcb.repeat(t,uid)
        now=time.process_time();_,v=pcb.registration(t,y);q,g=v['subpixel'];reg.append(dict(id=uid,dx=g['dx'],dy=g['dy'],cpu=time.process_time()-now))
        xy[uid]=centers(t,11)+[g['dx'],g['dy']]
        if r['role'] in ('test','extra'):gt[uid]=np.loadtxt(pcb.ROOT/'PCBData'/r['annotation'],dtype=int,ndmin=2).tolist()
        now=time.process_time();s,_=channels(t,q);timing.append(dict(id=uid,method='O',cpu=time.process_time()-now))
        if uid in hist:np.testing.assert_allclose(s,hist[uid],atol=2e-5,rtol=1e-6)
        maps[uid]={f'O_H{i+1}':a for i,a in enumerate(s.T)}
        for d in (121,64,32):
            now=time.process_time();tt,mt,rt=reconstruct(t,W,b,d);qq,mq,rq=reconstruct(q,W,b,d)
            ss,_=channels(tt,qq)
            timing.append(dict(id=uid,method=f'B{d}',cpu=time.process_time()-now))
            if d==121:assert np.array_equal(t,tt) and np.array_equal(q,qq) and np.array_equal(s,ss)
            for j,(a,c) in enumerate(zip(s.T,ss.T)):
                def top(v):return set(np.argsort(-v,kind='stable')[:5])&set(np.flatnonzero(v>0))
                audit.append(dict(id=uid,d=d,H=j+1,template_rmse=rt,query_rmse=rq,max_error=max(mt,mq),score_mae=np.mean(abs(a-c)),score_max=max(abs(a-c)),top5_shared=len(top(a)&top(c)),top5_union=len(top(a)|top(c))))
                maps[uid][f'B{d}_H{j+1}']=c
        data[uid]=(t,q)
    save('reconstruction',audit);save('registration',reg)
    hs=geometry(W);random=np.array([np.linalg.qr(rng.normal(size=(121,3)))[0] for _ in range(3)])
    scale=lambda h:np.sqrt((projected(dz,h)**2).mean(0)+1)
    sc=scale(hs);sr=scale(random)
    np.savez(OUT/'model.npz',W=W,b=b,sd=sd,geometry=hs,random=random,geometry_scale=sc,random_scale=sr)
    for uid,(t,q) in data.items():
        now=time.process_time();z=(blocks(q)-blocks(t))@W.T
        enc=time.process_time()-now
        now=time.process_time();m=maps[uid]
        m['A1']=np.sqrt(np.mean(z*z,axis=1)).round(9)
        m['A2']=np.sqrt(np.mean((z/sd)**2,axis=1))
        for d in (32,64):
            for k,sel in [('high',np.arange(d)),('low',np.r_[0,121-d+1:121])]:
                m[f'A_{k}{d}']=np.sqrt(np.mean(z[:,sel]**2,axis=1)).round(9)
        timing.append(dict(id=uid,method='A_family',cpu=enc+time.process_time()-now))
        now=time.process_time();c=projected(z,hs)/sc
        for i in range(3):m[f'C{i+1}']=c[:,i]
        m['C4']=c.max(1);timing.append(dict(id=uid,method='C_family',cpu=enc+time.process_time()-now))
        m['random']=np.max(projected(z,random)/sr,axis=1)
    save('timing',timing)
    names=list(next(iter(maps.values())))
    np.savez_compressed(OUT/'scores.npz',**{uid:np.column_stack([v[n] for n in names]) for uid,v in maps.items()})
    np.savez_compressed(OUT/'coordinates.npz',**xy)
    (OUT/'labels.json').write_text(json.dumps(gt));(OUT/'methods.json').write_text(json.dumps(names))
    from evaluate import evaluate,auc
    diagnostics=[]
    for j,x in enumerate(synth(6812,500)):
        z=x@W.T
        for norm in (False,True):
            u=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1) if norm else z
            for i,c in enumerate((projected(u,hs)/sc).T):
                diagnostics.extend(dict(kind=j,unit=int(norm),H=i+1,score=a) for a in c)
    save('geometry_responses',diagnostics)
    select=[]
    for i in range(3):
        for norm in (0,1):
            for negative in ('other','nuisance'):
                a=[v for v in diagnostics if v['H']==i+1 and v['unit']==norm and (v['kind']<3 if negative=='other' else v['kind'] in (i,3))]
                select.append(dict(H=i+1,unit=norm,negative=negative,auc=auc(np.array([v['score'] for v in a]),np.array([v['kind']==i for v in a]))))
    save('selectivity',select)
    evaluate()
    (OUT/'resources.json').write_text(json.dumps(dict(peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,platform=sys.platform,model_bytes=(OUT/'model.npz').stat().st_size)))
if __name__=='__main__':main()
