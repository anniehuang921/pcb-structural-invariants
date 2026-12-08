import json
import numpy as np
from data import *
def coordinates(off,shift):
    c=cfg['cell'];margin=cfg['margin'];n=(640-2*margin)//c
    row,col=np.divmod(np.arange(len(off)),n);dy,dx=np.divmod(off,c)
    return np.column_stack((margin+col*c+dx+shift[0],margin+row*c+dy+shift[1]))
def adjacency(points,b):
    edges={}
    for i,(x,y,xx,yy,cl) in enumerate(b):
        for j in np.flatnonzero((points[:,0]>=x)&(points[:,0]<xx)&(points[:,1]>=y)&(points[:,1]<yy)):
            edges.setdefault(j,[]).append(i)
    return edges
def add(point,edges,owner,seen):
    for box in edges.get(point,()):
        if box in seen:continue
        seen.add(box)
        if box not in owner or add(owner[box],edges,owner,seen):
            owner[box]=point;return True
    return False
def matching(idx,edges):
    owner={}
    for p in idx:add(p,edges,owner,set())
    return set(owner)
def select(s,k):
    order=np.argsort(-s,kind='stable')[:k]
    return order[s[order]>0]
def evaluate(w):
    folder=R/f'pred_{w}';names=json.loads((folder/'methods.json').read_text())
    items=[r for r in manifest if r['role']=='test'];val=[r for r in manifest if r['role']=='validation']
    read_scores=lambda r:np.load(folder/(r['id']+'.npz'))['scores']
    cal=np.concatenate([read_scores(r) for r in val],axis=1)
    thresholds=np.partition(cal,-21,axis=1)[:,-21];save(f'thresholds_{w}',[dict(method=n,tau=t,alerts=(a>t).sum(),images=len(val)) for n,t,a in zip(names,thresholds,cal)])
    gt=[boxes(r) for r in items];N=len(items);G=sum(map(len,gt));assert (N,G)==(74,464)
    sizes=[(a[:,2]-a[:,0])*(a[:,3]-a[:,1]) for a in gt]
    data=[dict(np.load(folder/(r['id']+'.npz'))) for r in items]
    result=[];curves=[];cases=[];pairs=[]
    for k,name in enumerate(names):
        s=np.array([d['scores'][k] for d in data]);nc=s.shape[1]
        edges=[adjacency(coordinates(d['offsets'][k],d['shift']),g) for d,g in zip(data,gt)]
        op={f'top{t}':[select(a,t) for a in s] for t in (1,3,5)}
        op['locked']=[np.flatnonzero(a>thresholds[k]) for a in s]
        flat=s.ravel();order=np.argsort(-flat,kind='stable');end=0;owners=[{} for _ in items];h=0
        curves.append(dict(method=name,fp_image=0,recall=0,threshold='inf'))
        best_end={b:0 for b in (.5,1,2,5)}
        while end<len(order) and flat[order[end]]>0:
            start=end;v=flat[order[end]];end+=1
            while end<len(order) and flat[order[end]]==v:end+=1
            for index in order[start:end]:
                frame,pt=divmod(int(index),nc)
                h+=int(add(pt,edges[frame],owners[frame],set()))
            fp=(end-h)/N;curves.append(dict(method=name,fp_image=fp,recall=h/G,threshold=v))
            for b in best_end:
                if fp<=b:best_end[b]=end
            if fp>5:break
        for b,t in best_end.items():
            ii=order[:t];op['froc'+str(b)]=[ii[ii//nc==i]%nc for i in range(N)]
        for operating,points in op.items():
            hits=[matching(p,e) for p,e in zip(points,edges)]
            H=sum(map(len,hits));alerts=sum(map(len,points))
            rec=dict(method=name,op=operating,hits=H,gt=G,alerts=alerts,recall=H/G,precision=H/alerts if alerts else '',fp_image=(alerts-H)/N)
            for label,lo,hi in [('tiny',0,256),('small',256,1024),('mid',1024,4096),('large',4096,np.inf)]:
                rec[label+'_gt']=sum(((a>lo)&(a<=hi)).sum() for a in sizes)
                rec[label+'_hits']=sum(sum(lo<a[j]<=hi for j in h) for a,h in zip(sizes,hits))
            result.append(rec)
            for r,hit,p,g in zip(items,hits,points,gt):
                cases.append(dict(method=name,op=operating,id=r['id'],hits=len(hit),alerts=len(p),gt=len(g),matched=' '.join(map(str,sorted(hit)))))
            if operating in ('locked','froc0.5'):pairs.extend((name,operating,r['id'],tuple(sorted(hit))) for r,hit in zip(items,hits))
    save(f'real_metrics_{w}',result);save(f'froc_{w}',curves);save(f'real_cases_{w}',cases)
    (R/f'paired_{w}.json').write_text(json.dumps(pairs))
if __name__=='__main__':
    import sys
    for w in ([int(sys.argv[1])] if len(sys.argv)>1 else cfg['scales']):evaluate(w)
