"""Re-estimate the 0.5 FP/image operating point in each paired bootstrap draw."""
from assess import *
def main():
    folder=R/'pred';names=json.loads((folder/'names.json').read_text())
    items=[r for r in manifest if r['role']=='test'];N=len(items);gt=[boxes(r) for r in items];G=np.array(list(map(len,gt)));ds=[dict(np.load(folder/(r['id']+'.npz'))) for r in items]
    groups=np.array([r['group'] for r in items]);rng=np.random.default_rng(151)
    iw=rng.multinomial(N,np.ones(N)/N,1200);ug,gi=np.unique(groups,return_inverse=True)
    gw=rng.multinomial(len(ug),np.ones(len(ug))/len(ug),1200)[:,gi]
    methods=['M0','M1a','M1b','M1c','M2a','M2b','M2c','multi_globalbase','pixNL']
    allv={};rows=[]
    for n in methods:
        k=names.index(n);events=[]
        for i,(d,b) in enumerate(zip(ds,gt)):
            s=d['s'][k];e=adjacency(coordinates(d['o'][k],d['shift']),b);o={};fp=0
            for p in np.argsort(-s,kind='stable'):
                if s[p]<=0:break
                h=int(add(p,e,o,set()));fp+=1-h;events.append((s[p],i,h))
                # Largest possible resampled group cohort has <= 4*max group size.
                if fp>max(N,len(ug)*np.bincount(gi).max())*.5:break
        events.sort(reverse=True);score,idx,h=np.array(events).T;idx=idx.astype(int);ends=np.flatnonzero(np.r_[np.diff(score)!=0,True])
        for unit,weight in [('image',iw),('group',gw)]:
            vals=[]
            for w in weight:
                weights=w[idx];hits=np.cumsum(weights*h)[ends];false=np.cumsum(weights*(1-h))[ends]
                j=np.searchsorted(false,.5*w.sum(),side='right')
                vals.append(hits[j-1]/(G@w) if j else 0.)
            allv[n,unit]=np.array(vals)
    for n in methods:
        for unit in ('group','image'):
            v=allv[n,unit]-allv['M0',unit];a,b=np.quantile(v,[.025,.975])
            rows.append(dict(method=n,unit=unit,replicates=len(v),lo=a,hi=b))
    save('reestimated_froc_ci',rows)
if __name__=='__main__':main()
