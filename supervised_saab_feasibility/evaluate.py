from common import *
def events(s,edges,N,G):
    # No point beyond G + 5N + 1 ranked alarms can satisfy the plotted FP budget.
    cut=np.partition(s.ravel(),-int(G+5*N+1))[-int(G+5*N+1)]
    idx=np.flatnonzero(s.ravel()>=cut);idx=idx[np.argsort(-s.ravel()[idx],kind='stable')]
    vals=s.ravel()[idx];ends=np.flatnonzero(np.r_[np.diff(vals)!=0,True])
    owner=[{} for _ in edges];hit=np.zeros(len(idx),int)
    for j,u in enumerate(idx):
        i,p=divmod(int(u),s.shape[1]);hit[j]=add(p,edges[i],owner[i],set())
    h=np.cumsum(hit)[ends];f=ends+1-h
    return np.r_[np.inf,vals[ends]],np.r_[0,h],np.r_[0,f]
def choose(th,h,f,budget):
    ix=np.flatnonzero(f<=budget);return float(th[ix[np.argmax(h[ix])]])
def main(role):
    tmp=Path('/tmp/pcb_sup_pred')/role;items=[r for r in read(D/'split_manifest.csv') if r['role']==role];names=json.loads((tmp/'names.json').read_text())
    ds=[dict(np.load(tmp/(r['id']+'.npz'))) for r in items];bs=[gt(r) for r in items];N=len(items);G=sum(map(len,bs))
    edges={k:[adjacency(d[k],b) for d,b in zip(ds,bs)] for k in ['p','native']}
    labels={k:np.zeros((N,3136),bool) for k in edges}
    for k,es in edges.items():
        for i,e in enumerate(es):labels[k][i,list(e)]=True
    lock={} if role=='validation' else json.loads((R/'locked.json').read_text())['thresholds']
    rows=[];curves=[];cases=[];types=[];fail=[];best={};taus={};failure_method='' if role=='validation' else json.loads((R/'locked.json').read_text())['winner']
    for j,n in enumerate(names):
        key='native' if n=='S0_native' else 'p';es=edges[key];s=np.stack([d['s'][j] for d in ds]);th,h,fp=events(s,es,N,G)
        t=[choose(th,h,fp,z*N) for z in [.5,1]];taus[n]=t
        if role=='validation':lock[n]=t
        weak=labels[key];auc,ap=rankmetrics(s[weak],s[~weak])
        for v,H,F in zip(th,h,fp):
            if F<=5*N:curves.append(dict(method=n,threshold=v,hits=H,recall=H/G,fp_image=F/N,precision=H/(H+F) if H+F else 1))
        for op,thr in zip(['locked05','locked10','curve05','curve10','top1','top3','top5'],[*lock[n],*t,None,None,None]):
            total=alerts=0;strata=Counter();den=Counter()
            for i,(a,b,e,r) in enumerate(zip(s,bs,es,items)):
                idx=np.argsort(-a,kind='stable')[:int(op[3:])] if thr is None else np.flatnonzero(a>=thr);matched=matching(idx,e);total+=len(matched);alerts+=len(idx)
                cases.append(dict(method=n,op=op,id=r['id'],group=r['group'],gt=len(b),alerts=len(idx),hits=len(matched),box_indices=' '.join(map(str,sorted(matched)))))
                if op=='locked05' and n in ('S0_common',failure_method):
                    for p in idx:
                        if p not in e:fail.append(dict(method=n,id=r['id'],kind='outside_box',x=ds[i][key][p,0],y=ds[i][key][p,1],score=a[p]))
                    for gi in set(range(len(b)))-matched:
                        x,y,X,Y,cl=b[gi];fail.append(dict(method=n,id=r['id'],kind='miss',x=(x+X)/2,y=(y+Y)/2,score=''))
                if op in ['curve05','locked05']:
                    for g,(x,y,X,Y,cl) in enumerate(b):
                        bins=['type_'+str(cl),'area_'+['<=256','257-1024','1025-4096','>4096'][np.searchsorted([256,1024,4096],(X-x)*(Y-y))],r['group']]
                        for name in bins:den[name]+=1;strata[name]+=int(g in matched)
            for k in den:types.append(dict(method=n,op=op,bin=k,hits=strata[k],gt=den[k]))
            rows.append(dict(method=n,op=op,threshold=thr,hits=total,gt=G,alerts=alerts,recall=total/G,precision=total/alerts if alerts else 0,fp_image=(alerts-total)/N,weak_auc=auc,weak_ap=ap))
            if op.startswith('curve'):best.setdefault(n,[]).append(total)
    for name,out in [('metrics',rows),('froc_pr',curves),('cases',cases),('strata',types),('failures',fail)]:write(R/(role+'_'+name+'.csv'),out)
    if role=='validation':
        cat=json.loads((M/'catalog.json').read_text());sa=[e for e in cat if e['rep']=='saab']
        def first(es):return max(es,key=lambda e:(*best[e['name']],-len(e['scales']),-int(e['context']),-int(e['family']!='lr')))['name']
        selected={fam:first([e for e in sa if e['family'] in fs]) for fam,fs in [('S1',['lr']),('S2',['mlp']),('S3',['milmax','millse'])]}
        win=max(selected.values(),key=lambda n:tuple(best[n]));keep=list(names[:4])
        for n in set(selected.values())|{e['name'] for e in sa if e['wd']==.001}:
            keep.append(n)
            if n in selected.values() or n.startswith('saab_7-11-13_sa_') or n.startswith('saab_7-11-13_s_lr'):
                keep.extend([rep+n[4:] for rep in ['pixel','dct']])
        (R/'locked.json').write_text(json.dumps(dict(winner=win,family=selected,methods=sorted(set(keep)),thresholds={n:[v if np.isfinite(v) else 1e30 for v in t] for n,t in taus.items()}),indent=1))
if __name__=='__main__':main(sys.argv[1])
