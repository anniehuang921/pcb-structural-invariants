import csv,itertools,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from field import Q,checks,key,patterns,signature,tolerance

OUT=Path("results")
W=11
AMPS=(-16,-4,4,16)


def emit(name,rows):
    with (OUT/name).open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)


def ideal():
    out=[]
    rng=np.random.default_rng(257)
    x=rng.integers(0,Q,(W,W))
    for layout in ("rows","repeat","both"):
        start=time.perf_counter()
        bins=Counter()
        for (p,),a in itertools.product(((i,) for i in range(W*W)),range(1,Q)):
            bins[key(signature(W,(p,),a,layout,True))]+=1
        # Verify syndrome of actual injected field patches against dictionary.
        for p in range(W*W):
            y=x.copy(); y.flat[p]=(y.flat[p]+13)%Q
            assert np.array_equal(checks(y-x,layout),signature(W,(p,),13,layout,True))
        n=sum(bins.values());pairs=sum(v*(v-1) for v in bins.values())
        out.append(dict(layout=layout,events=n,checks=W if layout=="rows" else 2*W,
                        nonzeros=W*W*(1 if layout=="rows" else 2),signatures=len(bins),
                        mean_candidates=sum(v*v for v in bins.values())/n,retention=1,
                        unique=sum(v for v in bins.values() if v==1)/n,
                        nonunique=sum(v for v in bins.values() if v>1)/n,
                        distinct_pair_collision=pairs/(n*(n-1)),enumeration_s=time.perf_counter()-start))
    emit("e1.csv",out)


def sample(rng,mode):
    big=rng.integers(45,211,(W+2,W+2),dtype=np.int32)
    x=big[1:-1,1:-1].copy(); z=x.copy()
    if mode in ("shift","mixed"):
        dy,dx=((0,1),(1,0),(0,-1),(-1,0))[rng.integers(4)]
        z=big[1+dy:1+dy+W,1+dx:1+dx+W].copy()
    if mode in ("brightness","mixed"):z+=rng.choice([-2,-1,1,2])
    if mode in ("noise","mixed"):
        z.flat[rng.integers(W*W)]+=rng.choice([-1,1])
    return x,z


def noisy():
    modes=("unchanged","brightness","noise","shift","mixed")
    rng=np.random.default_rng(257)
    states=[]
    for i in range(2000):
        x,z=sample(rng,modes[i%5]);states.append(checks(z-x))
    bank=tolerance(np.array(states))
    library=list(patterns(W,AMPS))
    h=np.array([signature(W,p,a,"both",True) for p,a in library])
    metrics=[];cases=[]
    for mode in modes:
        for trial in range(80):
            x,z=sample(rng,mode);p=int(rng.integers(W*W));a=int(rng.choice(AMPS));y=z.copy();y.flat[p]+=a
            for defective,obs in [(1,y),(0,z)]:
                residual=(checks(obs-x)-h)%Q
                exact=(residual==0).all(axis=1)
                left=np.zeros(len(h),bool);right=left.copy();joint=left.copy()
                for t in bank:
                    l=(residual[:,:W]==t[:W]).all(axis=1);r=(residual[:,W:]==t[W:]).all(axis=1)
                    left|=l;right|=r;joint|=l&r
                for model,keep in (("zero",exact),("marginal",left&right),("joint",joint)):
                    found=[library[k] for k in np.flatnonzero(keep)]
                    pos={v for s,b in found for v in s}
                    truth=((p,),a) if defective else ((),0)
                    cases.append(dict(mode=mode,trial=trial,defect=defective,model=model,
                             candidates=len(found),locations=len(pos),retain=int(truth in found),
                             position_retain=int(p in pos) if defective else 0,
                             unique_true=int(pos=={p} and not keep[0]) if defective else 0,
                             null_compatible=int(keep[0]),empty=int(not found)))
    emit("e2_cases.csv",cases)
    for group in itertools.product(modes,("zero","marginal","joint"),(0,1)):
        rows=[r for r in cases if (r["mode"],r["model"],r["defect"])==group]
        metrics.append(dict(zip(("mode","model","defect"),group),n=len(rows),
                       **{k:np.mean([r[k] for r in rows]) for k in list(rows[0])[4:]}))
    emit("e2.csv",metrics)
    (OUT/"e2_tolerance.json").write_text(json.dumps([v.tolist() for v in bank]))
if __name__=="__main__":
    OUT.mkdir(exist_ok=True);ideal();noisy()
