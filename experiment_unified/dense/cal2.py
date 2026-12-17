from stage1 import *
from checks import verify
scales=[7,11,13]
def components(y,m,s):
 t=blocks(y,s,4);r=t-predict(t,m)
 return back(r,s),back(r,s,4,3)
def p95():
 verify();data=train_data(750);rows=[];out=[]
 for s in scales:
    if s!=11:
        _,m,e=fit(data,s);rows.append(e);write(R/'fit2.csv',rows)
    else:m=load(s)[1]
    hs=np.zeros((2,200001),'i8');start=now()
    for i,(_,x,y) in enumerate(stream()):
        a=components(y,m,s)
        for j,v in enumerate(a):L.hist(V(v),v.size,V(hs[j]))
        if i%500==0:print(s,i,round(now()-start,1),flush=True)
    np.save(R/f'hist{s}.npy',hs)
    for j,h in enumerate(hs):
        k=(h.sum()-1)*.95;l=int(k);ix=np.searchsorted(h.cumsum(),[l+1,l+2])
        out.append(dict(s=s,j=j,low=int(ix[0]),high=int(ix[1]),rank=l-int(h[:ix[0]].sum()),frac=k-l))
    print(out[-2:],flush=True)
    (R/'bins.json').write_text(json.dumps(out))
if __name__=='__main__':p95()
