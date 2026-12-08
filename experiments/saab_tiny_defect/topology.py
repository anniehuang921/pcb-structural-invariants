"""Additional mask-verified breaks/bridges on held-out template crops."""
from data import *
from restoration import scores,crop
def components(mask):
    live=set(map(tuple,np.argwhere(mask)));total=0
    while live:
        total+=1;todo=[live.pop()]
        while todo:
            y,x=todo.pop()
            for q in ((y,x+1),(y,x-1),(y+1,x),(y-1,x)):
                if q in live:live.remove(q);todo.append(q)
    return total
def main():
    arr=np.load(R/'synthetic_test.npz')['images'];allx=crop(arr[0],11);alln=crop(arr[1],11)
    samples=[];normals=[];deltas=[];records=[];counts=Counter()
    for i,(x,n) in enumerate(zip(allx,alln)):
        mask=x.reshape(11,11)>=128;base=components(mask)
        for name in ('break','bridge'):
            if counts[name]>=128:continue
            found=False
            for transpose in (False,True):
                v=mask.T.copy() if transpose else mask.copy()
                for col in (5,4,6):
                    phase=v[:,col] if name=='break' else ~v[:,col]
                    edges=np.flatnonzero(np.diff(np.r_[False,phase,False]))
                    for start,end in edges.reshape(-1,2):
                        if start==0 or end==11 or end-start>7:continue
                        trial=v.copy();trial[start:end,col]=not phase[start] if name=='break' else True
                        after=components(trial)
                        if after-base!=(1 if name=='break' else -1):continue
                        target=trial.T if transpose else trial
                        edit=target!=mask
                        yy=x.copy();yy[edit.ravel()]=255 if name=='bridge' else 0
                        samples.append(x);normals.append(n);deltas.append(yy-x)
                        records.append(dict(id=i,shape=name,components_before=base,components_after=after,modified=int(edit.sum())))
                        counts[name]+=1;found=True;break
                    if found:break
                if found:break
    x=np.array(samples);n=np.array(normals);d=np.array(deltas);y=quant(n+d).astype(float)
    np.savez_compressed(R/'topology_challenge.npz',clean=x.astype('uint8'),normal=n.astype('uint8'),defect_only=quant(x+d),joint=y.astype('uint8'),mask=(y!=n))
    save('topology_cases',records)
    m=dict(np.load(R/'model_11.npz'));s=scores(m,x,y);normal=scores(m,x,n)
    from synth_eval import rankmetrics
    rows=[]
    for name,v in s.items():
        power=lambda a:abs(a).max(1) if a.ndim==2 else abs(a)
        for typ in counts:
            idx=np.array([r['shape']==typ for r in records])&(y!=n).any(1)
            a,b=power(v)[idx],power(normal[name])[idx]
            auc,ap=rankmetrics(a,b)
            rows.append(dict(method=name,shape=typ,n=len(a),auc=auc,ap=ap))
    save('topology_metrics',rows)
if __name__=='__main__':main()
