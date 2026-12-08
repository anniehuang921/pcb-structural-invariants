import csv,json,time
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from checks import pcb,centers,channels
from run import PARENT,read,assign,cutoff
OUT=Path(__file__).resolve().parent/'results'
NAMES=['H1_path','H2_width','H3_correlation','H4_clearance','H5_RMS','H6_gradient']
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');wr.writeheader();wr.writerows(rows)
def main():
    OUT.mkdir(exist_ok=True)
    rows=[r for r in read(PARENT/'results/manifest.csv') if r['role']!='fit']
    ds={};coverage=[];geometry={};maps={};cases=[];boxlog=[];limits=[];patterns=Counter();clpatterns=Counter()
    for r in rows:
        uid=r['id'];t,y=pcb.inputs(r);_,m=pcb.registration(t,y);cache={}
        for pol,(q,g) in m.items():
            offset=(g['dx'],g['dy'])
            if offset not in cache:
                tick=time.process_time();s,c=channels(t,q)
                cache[offset]=s,c,time.process_time()-tick
            s,c,elapsed=cache[offset];ds[uid,pol]=s;geometry[uid,pol]=centers(t,11)+offset
            if pol=='subpixel':maps[uid]=s.astype('float32')
            for j,k in enumerate(c):coverage.append(dict(id=uid,role=r['role'],policy=pol,H=['H2','H4'][j],template_anchors=k[0],
                matched_anchors=k[1],missing_anchors=k[0]-k[1],template_tiles=k[2],matched_tiles=k[3],tiles=len(s),feature_cpu_s=elapsed))
    for pol in pcb.POL:
        cal=np.concatenate([ds[r['id'],pol] for r in rows if r['role']=='cal'])
        tau=np.array([cutoff(v) for v in cal.T])
        limits.extend(dict(policy=pol,H=n,tau=v) for n,v in zip(NAMES,tau))
        for r in rows:
            uid=r['id'];s=ds[uid,pol];xy=geometry[uid,pol];a=s>tau;pred={}
            for j,name in enumerate(NAMES):
                v=s[:,j]
                pred[name,'locked']=np.where(a[:,j])[0]
                ranked=np.argsort(-v,kind='stable');pred[name,'top5']=ranked[v[ranked]>0][:5]
            for n in (4,6):
                votes=a[:,:n].sum(1)
                for k in range(1,n+1):pred[f'D{n}_ge{k}','locked']=np.where(votes>=k)[0]
            boxes=np.loadtxt(pcb.ROOT/'PCBData'/r['annotation'],dtype=int,ndmin=2) if r['role']=='test' else []
            masks=a.astype(int)@(2**np.arange(6))
            for m,n in zip(*np.unique(masks,return_counts=True)):patterns[pol,r['role'],m]+=int(n)
            for j,(l,b,rr,bb,cl) in enumerate(boxes):
                idx=(xy[:,0]>=l)&(xy[:,0]<rr)&(xy[:,1]>=b)&(xy[:,1]<bb)
                for m in np.unique(masks[idx]):clpatterns[pol,cl,int(m)]+=1
            for (name,op),idx in pred.items():
                owner=assign(xy[idx],boxes);rec=dict(policy=pol,id=uid,role=r['role'],method=name,op=op)
                cases.append(dict(**rec,hits=len(owner),alerts=len(idx),gt=len(boxes)))
                for j,box in enumerate(boxes):boxlog.append(dict(**rec,box=j,cl=box[-1],hit=int(j in owner)))
    acc=defaultdict(list)
    for r in cases:acc[r['policy'],r['role'],r['method'],r['op']].append(r)
    summary=[]
    for key,vals in acc.items():
        h,n,g=[sum(r[k] for r in vals) for k in ('hits','alerts','gt')]
        summary.append(dict(zip(('policy','role','method','op'),key),hits=h,gt=g,alerts=n,frames=len(vals),
            recall=h/g if g else '',precision=h/n if n else '',fp_image=(n-h)/len(vals)))
    for name,vals in [('summary',summary),('coverage',coverage),('images',cases),('boxes',boxlog),('thresholds',limits),
                      ('patterns',[dict(policy=p,role=r,mask=k,tiles=n) for (p,r,k),n in patterns.items()]),
                      ('class_patterns',[dict(policy=p,class_id=cl,mask=k,boxes_containing_pattern=n) for (p,cl,k),n in clpatterns.items()])]:save(name,vals)
    np.savez_compressed(OUT/'primary_scores.npz',**maps)
if __name__=='__main__':main()
