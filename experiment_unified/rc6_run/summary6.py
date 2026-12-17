from evaluate6 import *
from collections import defaultdict
from stage2 import nn
from overlap import on
def sumrun(jobs):
 Lb=ct.CDLL('./boot.so');out=[];delts=[];splits=[];strata=[];gg=[];ov=[];vals={};sets={}
 for job,names0 in jobs:
    folder=R/job/'test';mm=read(folder/'metrics.csv');cases=read(folder/'cases.csv');hits=read(folder/'gt.csv')
    for n in names0:
        rows=data('test',n,job);N=len(rows);G=np.array([len(b) for _,_,_,b,_ in rows],'i')
        groups=np.array([r['group'] for r,*_ in rows]);ug=np.unique(groups);rng=np.random.default_rng(20261216)
        tab={}
        for r in mm:
            if r['method']==n:tab[r['op']]=r;out.append(r)
        idv=[];inc=[];scores=[]
        for i,(_,p,s,b,e) in enumerate(rows):
            z=np.zeros(len(s),'i');owner={}
            for j in sorted(e):z[j]=augment(j,e,owner,set())
            idv.append(np.full(len(s),i,'i'));inc.append(z);scores.append(s)
        ss=np.concatenate(scores);ii=np.argsort(-ss,kind='stable');z=ss[ii]
        ends=np.r_[np.diff(z)!=0,True].astype('i');idv=np.concatenate(idv)[ii];inc=np.concatenate(inc)[ii]
        mats={'image':rng.multinomial(N,[1/N]*N,5000).astype('i'),'group':rng.multinomial(3,[1/3]*3,5000).astype('i')@np.array([groups==u for u in ug],'i'),'single':np.vstack([np.ones(N,'i'),*[groups==u for u in ug],*[groups!=u for u in ug]]).astype('i')}
        for unit,w in mats.items():
            a=np.zeros(len(w));Lb.resample(V(idv),V(inc),V(ends),len(ii),V(w),V(G),N,len(w),V(a))
            if unit=='single':
                assert abs(a[0]-float(tab['curve']['recall']))<1e-9
                for desc,t,g in zip(['all',*ug,*['omit_'+u for u in ug]],a,w@G):
                    splits.append(dict(method=n,subset=desc,gt=g,tp=round(t*g),curve_recall=t))
            else:
                vals[n,'curve',unit]=a
                for op in ['normal','valGT']:
                    v=[int(r['tp']) for r in cases if r['method']==n and r['op']==op]
                    if v:vals[n,op,unit]=(w@v)/(w@G)
        for op in ['curve','normal','valGT']:
            h=[r for r in hits if r['method']==n and r['op']==op]
            if h:
                sets[n,op]={r['id']+'_'+r['box'] for r in h if int(r['hit'])}
                for key in ['group','type','area']:
                    g=defaultdict(list)
                    for r in h:g[r[key] if key!='area' else ['257-1024','1025-4096','>4096'][int(np.searchsorted([1024,4096],int(r[key])))]].append(int(r['hit']))
                    for u,v in sorted(g.items()):strata.append(dict(method=n,op=op,key=key,value=u,tp=sum(v),den=len(v),recall=np.mean(v)))
        print(n,flush=True)
 for op in ['curve','normal','valGT']:
    for unit in ['image','group']:
        for k in 'bc':vals[k,op,unit]=np.mean([vals[k+str(i),op,unit] for i in range(3)],axis=0)
 for n,m in [('b','a'),('c','b')]+[(k+str(i),'a' if k=='b' else 'b'+str(i)) for i in range(3) for k in 'bc']:
    for op in ['curve','normal','valGT']:
        for unit in ['image','group']:
            if (n,op,unit) in vals and (m,op,unit) in vals:
                d=vals[n,op,unit]-vals[m,op,unit];lo,hi=np.percentile(d,[2.5,97.5]);delts.append(dict(a=n,b=m,op=op,unit=unit,low=lo,high=hi))
        if (n,op) in sets and (m,op) in sets:
            a,b=sets[n,op],sets[m,op]
            ov.append(dict(a=n,b=m,op=op,common=len(a&b),gain=len(a-b),loss=len(b-a),new=' '.join(sorted(a-b)),lost=' '.join(sorted(b-a))))
 write(R/'all.csv',out);write(R/'bootstrap.csv',delts);write(R/'groups.csv',splits);write(R/'strata.csv',strata);write(R/'overlap.csv',ov)
if __name__=='__main__':sumrun([(n,[n]) for n in 'a b0 b1 b2 c0 c1 c2'.split()])
