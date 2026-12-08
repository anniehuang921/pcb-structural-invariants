from baseline import *
from synth_eval import rankmetrics
def ops(s,edges,limit):
    n,c=s.shape;flat=s.ravel();order=np.argsort(-flat,kind='stable');end=h=0
    owners=[{} for _ in edges];best=(0,np.inf);curve=[(0,0,np.inf)]
    while end<len(order) and flat[order[end]]>0:
        v=flat[order[end]]
        while end<len(order) and flat[order[end]]==v:
            i,p=divmod(int(order[end]),c);end+=1;h+=int(add(p,edges[i],owners[i],set()))
        fp=end-h;curve.append((fp,h,v))
        if fp<=n*.5 and h>best[0]:best=h,v
        if fp>n*limit:break
    return best[1],curve
def ranks(a):
    u,i,c=np.unique(a,return_inverse=True,return_counts=True)
    return ((np.cumsum(c)-.5*c)[i]).reshape(a.shape)
def main():
    folder=R/'pred';names=json.loads((folder/'names.json').read_text());taus={};cases=[];sub=[];curves=[];metrics=[];allhits={};ci=[];failed=[]
    for role in ('validation','test'):
        items=[r for r in manifest if r['role']==role];ds=[dict(np.load(folder/(r['id']+'.npz'))) for r in items];gt=[boxes(r) for r in items];G=sum(map(len,gt))
        center=np.full(3136,60);weak=np.zeros((len(ds),3136),bool)
        for i,d in enumerate(ds):weak[i,list(adjacency(coordinates(center,d['shift']),gt[i]))]=True
        ref=np.array([d['s'][names.index('M0')] for d in ds]);rr=ranks(ref.ravel())
        for k,n in enumerate(names):
            s=np.array([d['s'][k] for d in ds]);positions=[coordinates(d['o'][k],d['shift']) for d in ds];edges=[adjacency(p,b) for p,b in zip(positions,gt)]
            tau,cv=ops(s,edges,5 if role=='test' else .5)
            if role=='validation':taus[n]=tau;continue
            curves.extend(dict(method=n,fp_image=fp/len(ds),recall=h/G,tau=v) for fp,h,v in cv)
            auc,ap=rankmetrics(s[weak],s[~weak]);rho=np.corrcoef(rr,ranks(s.ravel()))[0,1]
            for op in ('locked','froc05','top1','top3','top5'):
                total=alerts=0;gtset=set();hit_a=[];pred_a=[]
                for j,(r,a,e,b) in enumerate(zip(items,s,edges,gt)):
                    idx=np.flatnonzero(a>=(taus[n] if op=='locked' else tau)) if not op.startswith('top') else np.argsort(-a,kind='stable')[:int(op[3:])]
                    idx=idx[a[idx]>0];h=matching(idx,e);hit_a.append(len(h));pred_a.append(len(idx));total+=len(h);alerts+=len(idx);gtset.update((j,t) for t in h)
                    cases.append(dict(method=n,op=op,id=r['id'],group=r['group'],hits=len(h),gt=len(b),alerts=len(idx),matched=' '.join(map(str,sorted(h)))))
                    if op=='locked' and n in ('M0','M1c','M2b','M2c'):
                        for it in idx:
                            if it not in e:failed.append(dict(id=r['id'],method=n,kind='outside_GT',index=it,x=positions[j][it,0],y=positions[j][it,1],score=a[it]))
                        for it in set(range(len(b)))-h:failed.append(dict(id=r['id'],method=n,kind='missed_box',index=it,x=(b[it,0]+b[it,2])/2,y=(b[it,1]+b[it,3])/2,score=''))
                allhits[n,op]=gtset
                metrics.append(dict(method=n,op=op,tau=taus[n] if op=='locked' else tau if op=='froc05' else '',hits=total,gt=G,recall=total/G,fp_image=(alerts-total)/len(ds),alerts=alerts,precision=total/alerts if alerts else '',rank_rho=rho,center_auc=auc,center_ap=ap))
                if op not in ('locked','froc05'):continue
                for field in ('class','area','group'):
                    bins={}
                    for j,b in enumerate(gt):
                        for i,(x,y,X,Y,cl) in enumerate(b):
                            key=str(cl) if field=='class' else items[j]['group'] if field=='group' else ['<=256','257-1024','1025-4096','>4096'][np.searchsorted([256,1024,4096],(X-x)*(Y-y))]
                            bins.setdefault(key,[0,0]);bins[key][0]+=int((j,i) in gtset);bins[key][1]+=1
                    if field=='area':bins.setdefault('<=256',[0,0])
                    for key,(h,g) in bins.items():sub.append(dict(method=n,op=op,field=field,bin=key,hits=h,gt=g))
    for op in ('locked','froc05'):
        ref=allhits['M0',op];gsize=np.array(list(map(len,gt)))
        for n in names:
            h=allhits[n,op];delta=np.array([sum(j==i for j,_ in h)-sum(j==i for j,_ in ref) for i in range(len(gt))])
            for unit in ('image','group'):
                ix=[np.array([i]) for i in range(len(gt))] if unit=='image' else [np.flatnonzero(np.array([r['group'] for r in items])==g) for g in sorted({r['group'] for r in items})]
                dd=np.array([delta[i].sum() for i in ix]);gg=np.array([gsize[i].sum() for i in ix]);bs=np.random.default_rng(601).integers(len(ix),size=(4000,len(ix)));lo,hi=np.quantile(dd[bs].sum(1)/gg[bs].sum(1),[.025,.975])
                ci.append(dict(method=n,op=op,unit=unit,gained=len(h-ref),lost=len(ref-h),delta=delta.sum()/sum(gsize),ci_lo=lo,ci_hi=hi))
    save('metrics',metrics);save('froc',curves);save('cases',cases);save('strata',sub);save('paired',ci);save('failure_cases',failed)
    save('overlap',[dict(op=o,method=n,versus=v,unique=len(allhits[n,o]-allhits[v,o]),shared=len(allhits[n,o]&allhits[v,o])) for o in ('froc05','locked') for n in ('M0','M1c','M2b','M2c') for v in ('M0','M1c','M2b','M2c')])
if __name__=='__main__':main()
