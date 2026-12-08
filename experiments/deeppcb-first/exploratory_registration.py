"""Validate a global translation from image pixels, then test at locked thresholds."""
import csv
import json
from pathlib import Path
import numpy as np
import experiment as e

OUT=Path("results_registration")
OUT.mkdir(exist_ok=True)
e.OUT=OUT
e.NAMES=("abs_xor","abs_mean3","general3","general7")
e.MARGIN=11
e.FROC_BUDGETS=(.5,1,2,5,10,20,50,100,200,400)
REACH=8


def displacement(t,i):
    """Search global integer shifts; median of four quadrant disagreement rates."""
    h,w=t.shape
    inner=t[REACH:h-REACH:4,REACH:w-REACH:4]
    hy,hx=(n//2 for n in inner.shape)
    best=(float("inf"),0,0,0)
    zero=None
    for dy in range(-REACH,REACH+1):
        for dx in range(-REACH,REACH+1):
            m=i[REACH+dy:h-REACH+dy:4,REACH+dx:w-REACH+dx:4]!=inner
            by_region=[part.mean() for part in (m[:hy,:hx],m[:hy,hx:],m[hy:,:hx],m[hy:,hx:])]
            cost=float(np.median(by_region))
            if (dy,dx)==(0,0): zero=cost
            best=min(best,(cost,abs(dy)+abs(dx),dy,dx))
    if zero-best[0]<.005:
        return 0,0,zero,zero
    return best[2],best[3],zero,best[0]


def align(cache):
    result=[]
    shifts=[]
    for r,(t,i,b) in cache:
        dy,dx,zero,end=displacement(t,i)
        r2=e.shift(i,-dy,-dx)
        boxes=b-np.array([dx,dy,dx,dy,0])
        result.append((r,(t,r2,boxes)))
        shifts.append(dict(id=r["id"],group=r["group"],role=r["role"],dy=dy,dx=dx,mismatch_before=zero,mismatch_after=end))
    return result,shifts


def main():
    rows=json.loads(Path("sample.json").read_text())
    parts={role:[(r,e.read_record(r)) for r in rows if r["role"]==role]
           for role in ("validation","test")}
    ops,_=e.fit_operators([r for r in rows if r["role"]=="fit"])
    val,vs=align(parts["validation"])
    test,ts=align(parts["test"])
    all_shifts=vs+ts
    e.csv_save("shifts",all_shifts)
    lookup={r["id"]:r for r in all_shifts}
    rows=list(csv.DictReader(open("results_final/alignment_landmarks.csv")))
    after=np.array([np.hypot(int(r["dx"])-lookup[r["pair"]]["dx"],int(r["dy"])-lookup[r["pair"]]["dy"]) for r in rows])
    before=np.array([float(r["magnitude"]) for r in rows])
    summary={"aligned":sum(s["dy"]!=0 or s["dx"]!=0 for s in all_shifts),
             "pairs":len(all_shifts),"p90_before":float(np.quantile(before,.9,method="higher")),
             "p90_after":float(np.quantile(after,.9,method="higher")),
             "coverage_after":[float(np.mean(after<=k)) for k in range(1,6)]}
    baseline,_,_=e.evaluation("validation_original",parts["validation"],ops)
    v,_,_=e.evaluation("validation_aligned",val,ops)
    opts={n:(m["cuts"],m["cuts"].index(m["threshold"])) for n,m in v.items()}
    opts0={n:(m["cuts"],m["cuts"].index(m["threshold"])) for n,m in baseline.items()}
    (OUT/"frozen_config.json").write_text(json.dumps({"aligned":opts,"original":opts0},indent=2))
    model="general7"
    reply0,_,_=e.evaluation("test_original",parts["test"],ops,opts0)
    reply,_,_=e.evaluation("test_aligned",test,ops,opts)
    summary.update(validation=v,test=reply,validation_original=baseline,test_original=reply0)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    # Separate pre/post registration comparison above; here keep original pairs and a useful loose operating point.
    # Threshold chosen entirely on validation. Shift results share the 8 px stress ROI.
    selected={k:m["frontier"]["400"] for k,m in baseline.items()}
    summary["stress_400_thresholds"]={k:v["threshold"] for k,v in selected.items()}
    summary["stress_400"]=e.stress_test(parts["test"],ops,selected,("abs_xor","abs_mean3","general3",model))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
