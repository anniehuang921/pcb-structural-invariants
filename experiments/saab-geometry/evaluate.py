"""One-to-one maximum matching including overlapping boxes and tied score levels."""
import json
import numpy as np
from run_saab import OUT,read,save

def roc(scores,positive):
    idx=np.argsort(-scores,kind='stable')
    end=np.flatnonzero(np.r_[scores[idx][1:]!=scores[idx][:-1],True])
    tp=positive[idx].cumsum()[end];fp=end+1-tp
    return np.r_[0,fp/fp[-1]],np.r_[0,tp/tp[-1]]
def auc(scores,positive):
    x,y=roc(scores,positive)
    return float(np.trapezoid(y,x))
def add(p,owner,edges,seen):
    for b in edges.get(p,()):
        if b in seen:continue
        seen.add(b)
        if b not in owner or add(owner[b],owner,edges,seen):
            owner[b]=p
            return True
    return False
def evaluate():
    arrays=np.load(OUT/'scores.npz');xs=np.load(OUT/'coordinates.npz')
    gt=json.loads((OUT/'labels.json').read_text());names=json.loads((OUT/'methods.json').read_text())
    rr=read(OUT/'manifest.csv')
    data={u:arrays[u] for u in arrays.files};xy={u:xs[u] for u in xs.files}
    ids=lambda role:[r['id'] for r in rr if r['role']==role]
    cal=np.concatenate([data[u] for u in ids('cal')]);tau=np.sort(cal,axis=0)[-7]
    save('thresholds',[dict(method=n,threshold=t,cal_alerts=int((cal[:,i]>t).sum())) for i,(n,t) in enumerate(zip(names,tau))])
    summary=[];curves=[];boxlog=[];increments=[];joint=[];images=[]
    for role in ('test','extra'):
        us=ids(role);n=len(us)
        scores=np.concatenate([data[u] for u in us]);length=len(data[us[0]])
        edges={};weak=np.zeros(len(scores),bool);ng=0
        for i,u in enumerate(us):
            for j,(l,t,r,b,cl) in enumerate(gt[u]):
                pi=np.flatnonzero((xy[u][:,0]>=l)&(xy[u][:,0]<r)&(xy[u][:,1]>=t)&(xy[u][:,1]<b))+i*length
                weak[pi]=True
                for p in pi:edges.setdefault(p,[]).append((u,j))
            ng+=len(gt[u])
        allhits={}
        for k,name in enumerate(names):
            s=scores[:,k];x,y=roc(s,weak)
            area=float(np.trapezoid(y,x))
            for q in np.linspace(0,1,201):
                curves.append(dict(role=role,method=name,curve='ROC',x=q,y=np.interp(q,x,y)))
            top=[]
            for i,u in enumerate(us):
                sub=data[u][:,k];idx=np.argsort(-sub,kind='stable')[:5]
                top.extend(idx[sub[idx]>0]+i*length)
            order=np.argsort(-s,kind='stable');owner={};best=[];end=0
            curves.append(dict(role=role,method=name,curve='FROC',x=0,y=0))
            while end<len(s) and s[order[end]]>0:
                start=end;score=s[order[end]]
                end+=1
                while end<len(s) and s[order[end]]==score:end+=1
                for p in order[start:end]:add(p,owner,edges,set())
                fp=(end-len(owner))/n
                curves.append(dict(role=role,method=name,curve='FROC',x=fp,y=len(owner)/ng))
                if fp<=.5:best=order[:end].copy()
                if fp>5:break
            for op,idx in [('top5',top),('locked',np.flatnonzero(s>tau[k])),('froc05',best)]:
                owner={}
                for p in idx:add(p,owner,edges,set())
                hit=set(owner);allhits[name,op]=hit
                h=len(hit);a=len(idx)
                summary.append(dict(role=role,method=name,op=op,hits=h,gt=ng,alerts=a,precision=h/a if a else '',recall=h/ng,fp_image=(a-h)/n,weak_auc=area))
                for i,u in enumerate(us):
                    nh=sum((u,j) in hit for j in range(len(gt[u])));na=sum(i*length<=p<(i+1)*length for p in idx)
                    images.append(dict(role=role,id=u,method=name,op=op,hits=nh,alerts=na,gt=len(gt[u])))
                    for j,bb in enumerate(gt[u]):
                        boxlog.append(dict(role=role,id=u,box=j,cl=bb[-1],method=name,op=op,hit=int((u,j) in hit)))
        for op in ('top5','locked','froc05'):
            c=allhits['C4',op]
            for name in ('A1','A2','random'):
                a=allhits[name,op];increments.append(dict(role=role,op=op,base=name,shared=len(c&a),C_only=len(c-a),base_only=len(a-c)))
            for mask in range(8):
                keys=[allhits[n,op] for n in ('C1','C2','C3')]
                count=sum(sum(2**j for j,h in enumerate(keys) if (u,i) in h)==mask for u in us for i in range(len(gt[u])))
                joint.append(dict(role=role,op=op,unit='box',mask=mask,count=count))
        trig=scores[:,[names.index('C'+str(i)) for i in (1,2,3)]]>tau[[names.index('C'+str(i)) for i in (1,2,3)]]
        for m,count in enumerate(np.bincount(trig@np.array([1,2,4]),minlength=8)):
            joint.append(dict(role=role,op='locked',unit='tile',mask=m,count=count))
    for name,vals in [('metrics',summary),('curves',curves),('hits',boxlog),('increments',increments),('joint',joint),('images',images)]:save(name,vals)
if __name__=='__main__':evaluate()
