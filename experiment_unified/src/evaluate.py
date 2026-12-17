"""Only boxes in this module or isolated audit. Inputs are post-P0 point scores."""
import numpy as np
from preprocess import cfg
def nms(points,scores,r=cfg['nms_distance']):
    s=np.asarray(scores,float)
    if not np.isfinite(s).all() or len(points)!=len(s): raise ValueError('invalid scores')
    kept=[]; cells={}
    for i in np.argsort(-s,kind='stable'):
        x,y=map(int,points[i]); u,v=x//r,y//r
        if any((x-a)**2+(y-b)**2<r*r for j in range(u-1,u+2) for k in range(v-1,v+2)
               for a,b in cells.get((j,k),())): continue
        cells.setdefault((u,v),[]).append((x,y)); kept.append(int(i))
    return kept
def edges(points,boxes):
    out={}
    for j,(x,y,X,Y,*_) in enumerate(boxes):
        for i in np.flatnonzero((points[:,0]>=x)&(points[:,0]<X)&(points[:,1]>=y)&(points[:,1]<Y)):
            out.setdefault(int(i),[]).append(j)
    return out
def augment(i,e,owner,seen):
    for j in e.get(i,()):
        if j in seen: continue
        seen.add(j)
        if j not in owner or augment(owner[j],e,owner,seen):
            owner[j]=i
            return True
    return False
def match(order,e):
    owner={}
    for i in order: augment(i,e,owner,set())
    return owner
def metrics(t,tp,n,N,G):
    return dict(threshold=t,tp=tp,preds=n,fp=n-tp,fpi=(n-tp)/N,
                recall=tp/G if G else None,precision=tp/n if n else None)
def curve(cases):
    # (coordinates, scores, boxes), all images included, including zero-GT.
    from itertools import groupby
    events=[]; E=[]; owners=[]; G=0
    for k,(p,s,b) in enumerate(cases):
        E.append(edges(p,b)); owners.append({}); G+=len(b)
        events.extend((float(s[i]),k,i) for i in nms(p,s))
    N=len(E)
    if not N: raise ValueError('empty dataset')
    yield metrics(float('inf'),0,0,N,G)
    tp=n=0
    for t,group in groupby(sorted(events,key=lambda a:-a[0]),key=lambda a:a[0]):
        for _,k,i in group:
            n+=1; tp+=augment(i,E[k],owners[k],set())
        yield metrics(t,tp,n,N,G)
def at_budget(rows,limit=.5):
    return max((r for r in rows if r['fpi']<=limit),key=lambda r:(r['tp'],-r['fp'],r['threshold']))
def normal_threshold(post_nms_scores,budget=.5):
    # No GT argument. Exclude entire tie at first disallowed rank.
    a=np.concatenate(post_nms_scores).astype(float)
    if not np.isfinite(a).all(): raise ValueError('nonfinite')
    k=int(budget*len(post_nms_scores))
    return np.nextafter(np.sort(a)[-1-k],np.inf) if len(a)>k else -np.inf
def apply(cases,threshold=None,top=None):
    if (threshold is None)==(top is None): raise ValueError('choose threshold or top')
    pairs=[]; n=G=0
    for p,s,b in cases:
        idx=nms(p,s)
        idx=idx[:top] if top is not None else [i for i in idx if float(s[i])>=threshold]
        pairs.append(match(idx,edges(p,b))); n+=len(idx); G+=len(b)
    return metrics(threshold,sum(map(len,pairs)),n,len(pairs),G),pairs
