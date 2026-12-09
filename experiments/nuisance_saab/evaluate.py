from run import *
from assess import ops,matching,adjacency,coordinates,add
def main():
    names=json.loads((R/'pred/names.json').read_text());taus={};cases=[];summary=[];curves=[];strata=[];overlap=[];fail=[];interval=[];peaks=[]
    for role in ['validation','test']:
        rows=[r for r in manifest if r['role']==role];groups=np.array([r['group'] for r in rows]);ug,gi=np.unique(groups,return_inverse=True)
        data=[dict(np.load(R/'pred'/(r['id']+'.npz'))) for r in rows];gt=[boxes(r) for r in rows];G=np.array(list(map(len,gt)));N=len(rows)
        rng=np.random.default_rng(151);wt={'image':rng.multinomial(N,np.ones(N)/N,1200),'group':rng.multinomial(len(ug),np.ones(len(ug))/len(ug),1200)[:,gi]}
        scoresets={};bs={}
        for j,n in enumerate(names):
            s=np.stack([d['s'][j] for d in data]);pos=[coordinates(d['o'][j],d['shift']) for d in data];edges=[adjacency(p,b) for p,b in zip(pos,gt)]
            tau,curve=ops(s,edges,5)
            if role=='validation':taus[n]=tau
            curves.extend(dict(role=role,method=n,fp_image=f/N,recall=h/G.sum(),threshold=t) for f,h,t in curve)
            events=[]
            for i,a in enumerate(s):
                owner={};fp=0
                for p in np.argsort(-a,kind='stable'):
                    if a[p]<=0:break
                    hit=int(add(p,edges[i],owner,set()));fp+=1-hit;events.append((a[p],i,hit))
                    if fp>max(N,np.bincount(gi).max()*len(ug))*.5:break
            events.sort(reverse=True);sc,idx,h=np.array(events).T;idx=idx.astype(int);ends=np.flatnonzero(np.r_[np.diff(sc)!=0,True])
            for u,W in wt.items():
                vals=[]
                for w in W:
                    hsum=np.cumsum(w[idx]*h)[ends];fsum=np.cumsum(w[idx]*(1-h))[ends];last=np.searchsorted(fsum,.5*w.sum(),side='right')
                    vals.append(hsum[last-1]/(w@G) if last else 0.)
                bs[n,u,'froc05']=np.array(vals)
            for op in ['locked','froc05','top1','top3','top5']:
                th=taus[n] if op=='locked' else tau;ids=set();alerts=0;hc=[]
                for i,(r,a,e) in enumerate(zip(rows,s,edges)):
                    idx=np.argsort(-a,kind='stable')[:int(op[3:])] if op.startswith('top') else np.flatnonzero(a>=th)
                    idx=idx[a[idx]>0];hits=matching(idx,e);hc.append(len(hits));alerts+=len(idx);ids.update((i,k) for k in hits)
                    cases.append(dict(role=role,method=n,op=op,id=r['id'],group=r['group'],gt=G[i],alerts=len(idx),matched=' '.join(map(str,sorted(hits))),hits=len(hits)))
                    if op=='locked':
                        for p in idx:
                            peaks.append(dict(role=role,id=r['id'],method=n,x=pos[i][p,0],y=pos[i][p,1],score=a[p],covers_box=int(p in e)))
                        for k in set(range(G[i]))-hits:
                            fail.append(dict(role=role,id=r['id'],method=n,missed_box=k))
                if op=='locked':
                    for u,W in wt.items():bs[n,u,op]=(W@hc)/(W@G)
                scoresets[n,op]=ids;h=len(ids)
                summary.append(dict(role=role,method=n,op=op,hits=h,gt=G.sum(),alerts=alerts,fp_image=(alerts-h)/N,recall=h/G.sum(),precision=h/alerts if alerts else '',threshold=th if not op.startswith('top') else ''))
                if op in ('locked','froc05'):
                    bins={}
                    for i,b in enumerate(gt):
                        for k,(x,y,X,Y,c) in enumerate(b):
                            for field,key in [('type',c),('group',groups[i]),('area',['<=256','257-1024','1025-4096','>4096'][np.searchsorted([256,1024,4096],(X-x)*(Y-y))])]:
                                v=bins.setdefault((field,key),[0,0]);v[0]+=int((i,k) in ids);v[1]+=1
                    bins.setdefault(('area','<=256'),[0,0])
                    for (f,k),(hit,g) in bins.items():strata.append(dict(role=role,method=n,op=op,field=f,bin=k,hits=hit,gt=g))
        for op in ['locked','froc05']:
            for a,b in [('B2','B1'),('s7','s11'),('s7','s13'),('s11','s13')]+[(n,b) for n in ['B3a','B3b','B3c'] for b in ['B2','B5'+n[-1]]]+[('E'+n,'EB2') for n in ['B3a','B3b','B3c']]:
                A=scoresets[a,op];B=scoresets[b,op]
                overlap.append(dict(role=role,op=op,method=a,ref=b,gained=len(A-B),lost=len(B-A),shared=len(A&B)))
                for u in wt:
                    v=bs[a,u,op]-bs[b,u,op];lo,hi=np.quantile(v,[.025,.975])
                    interval.append(dict(role=role,op=op,method=a,ref=b,unit=u,delta=(len(A)-len(B))/G.sum(),lo=lo,hi=hi))
        if role=='validation':
            def subset(n,g):return sum(groups[i]==g for i,k in scoresets[n,'froc05'])
            gate=all(subset('B3a',g)>subset(ref,g) for ref in ['B2','B5a'] for g in ug)
            (R/'gate.json').write_text(json.dumps(dict(eligible=bool(gate),group_hits={str(g):{n:int(subset(n,g)) for n in ['B3a','B2','B5a']} for g in ug}),indent=2))
    for n,rows in [('metrics',summary),('froc',curves),('cases',cases),('strata',strata),('overlap',overlap),('bootstrap',interval),('locked_peaks',peaks),('misses',fail)]:save(n,rows)
if __name__=='__main__':main()
