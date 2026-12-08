import numpy as np
from data import R,save,cfg
from restoration import crop,scores
def rankmetrics(a,b):
    s=np.r_[a,b];y=np.arange(len(s))<len(a)
    if not len(a) or not len(b):return np.nan,np.nan
    idx=np.argsort(-s,kind='stable');end=np.flatnonzero(np.r_[np.diff(s[idx])!=0,True])
    tp=np.r_[0,np.cumsum(y[idx])[end]];fp=np.r_[0,end+1-tp[1:]]
    return np.trapezoid(tp/len(a),fp/len(b)),np.sum(np.diff(tp)/len(a)*tp[1:]/(end+1))
def evaluate(m,valid,test,meta):
    w=11;xx,n,e,y=[crop(a,w) for a in test]
    base=scores(m,xx,n);joint=scores(m,xx,y);alone=scores(m,xx,e)
    xcal,ncal=[crop(a,w) for a in valid[:2]];cal=scores(m,xcal,ncal)
    masks=n!=y;ids=np.flatnonzero(masks.any(1));rows=[];cases=[]
    for name,v in joint.items():
        normal=base[name];cl=cal[name]
        def maps(v):
            if v.ndim==2:return abs(v)
            out=np.zeros((len(v),121));out[:,60]=abs(v);return out
        score=lambda v:abs(v).max(1) if v.ndim==2 else abs(v)
        a,b=score(v),score(normal);thr=np.quantile(score(cl),.99,method='higher')
        pixelthr=np.quantile(maps(cl),.99,method='higher')
        pred=maps(v)>pixelthr
        iou=(pred&masks).sum(1)/np.maximum(1,(pred|masks).sum(1))
        dist=[]
        for i,peak in enumerate(maps(v).argmax(1)):
            py,px=divmod(int(peak),w);iy,ix=np.where(masks[i].reshape(w,w))
            dist.append(float(np.sqrt((iy-py)**2+(ix-px)**2).min()) if len(ix) else np.nan)
        for i in ids:
            cases.append(dict(sample=i,method=name,score=a[i],normal=b[i],defect_only=score(alone[name][i:i+1])[0],hit=int(a[i]>thr),iou=iou[i],peak_error=dist[i],area=masks[i].sum()))
        groups={'all':ids}
        for key in ('shape','amp','location','challenge','nuisance'):
            for value in set(meta[i][key] for i in ids):groups[f'{key}={value}']=[i for i in ids if meta[i][key]==value]
        for area,keep in [('1',masks.sum(1)==1),('2-9',(masks.sum(1)>1)&(masks.sum(1)<=9)),('10+',masks.sum(1)>9)]:
            groups['actual_area='+area]=np.flatnonzero(keep)
        for key,idx in groups.items():
            if not len(idx):continue
            auc,ap=rankmetrics(a[idx],b[idx])
            rows.append(dict(method=name,group=key,n=len(idx),auc=auc,ap=ap,recall=(a[idx]>thr).mean(),fpr=(b[idx]>thr).mean(),iou=iou[idx].mean(),energy_ratio=np.mean(a[idx]**2)/(np.mean(b[idx]**2)+1),peak_error=np.mean(np.array(dist)[idx]),threshold=thr,pixel_threshold=pixelthr))
    save('synthetic_metrics',rows);save('synthetic_case_scores',cases)
