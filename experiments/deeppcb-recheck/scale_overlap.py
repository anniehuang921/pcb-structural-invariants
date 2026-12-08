"""Measure same-label overlap and test larger windows without changing the candidate budget."""
import csv
import itertools
import json
import runpy
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

prior, prev, out = map(lambda p:Path(p).resolve(),sys.argv[1:])
sys.argv = [str(Path(__file__).with_name("recheck.py")),str(prior),str(out)]
e = runpy.run_path(sys.argv[0],run_name="overlap_support")
first = e["first"]
sizes=(3,5,7,9,11,13)
keys=[f"local_{kind}{size}" for size in sizes for kind in ("rms","proj")]

manifest=json.loads((prior/"sample.json").read_text())
roles={
    "validation":[r for r in manifest if r["group"]=="group92000" and r["role"]=="validation"],
    "test":[r for r in manifest if r["role"]=="test"],
}
existing=defaultdict(list)
with (prev/"candidates.csv").open() as f:
    for row in csv.DictReader(f):
        if row["method"] in keys:
            existing[(row["phase"],row["id"],row["method"])].append(
                (int(row["x"]),int(row["y"]),float(row["score"])))
sets=defaultdict(set)
box_sets=defaultdict(set)
small=set()
metrics=[]
target_list=[]
val_cut={}
for phase, samples in roles.items():
    grouped=defaultdict(list)
    times=defaultdict(list)
    for row in samples:
        t,i,b=first.read_record(row)
        b=b[(b[:,2]>20)&(b[:,3]>20)&(b[:,0]<620)&(b[:,1]<620)]
        if phase=="test":
            for j,(x1,y1,x2,y2,cls) in enumerate(b):
                uid=(row["id"],j)
                area=int((x2-x1)*(y2-y1))
                if area<=1024: small.add(uid)
                target_list.append(dict(id=row["id"],index=j,area=area,class_id=int(cls)))
        _,l,_,_,_=e["register"](t,i)
        for size in sizes:
            for kind in ("rms","proj"):
                key=f"local_{kind}{size}"
                if size>7:
                    start=time.perf_counter()
                    score=e["maps"](l,i,size,kind=="proj")
                    times[key].append((time.perf_counter()-start)*1000)
                    scored=e["record"](row,key,score,b)
                else:
                    p=existing[(phase,row["id"],key)]
                    scored=dict(id=row["id"],group=row["group"],method=key,
                                scores=np.array([v[2] for v in p]),candidates=p,
                                matches=e["matched_prefix"](p,b),boxes=b)
                grouped[key].append(scored)
                if phase=="test":
                    n=min(5,len(scored["candidates"]))
                    sets[key].update((row["id"],int(j)) for j in np.flatnonzero(scored["matches"][n]))
                    xy=np.array([p[:2] for p in scored["candidates"][:n]],dtype=int).reshape(-1,2)
                    indices=first.match(np.c_[xy-20,xy+20],b[:,:4],.33)
                    box_sets[key].update((row["id"],int(j)) for j in indices)
    for key, records in grouped.items():
        best_at_two=e["best"](e["curve"](records),2)
        if phase=="validation":
            val_cut[key]=best_at_two[0] if best_at_two[1] else None
            metrics.append(dict(phase=phase,method=key,mode="calibration2",
                                cutoff=val_cut[key],hits=best_at_two[1] if val_cut[key] is not None else None,
                                fp_per_image=best_at_two[2] if val_cut[key] is not None else None))
        else:
            cut=val_cut[key]
            if cut is not None:
                value,_=e["evaluate"](records,cut)
                metrics.append(dict(phase=phase,method=key,mode="locked2",cutoff=cut,**value))
            metrics.append(dict(phase=phase,method=key,mode="descriptive2",cutoff=best_at_two[0],
                                hits=best_at_two[1],fp_per_image=best_at_two[2]))
        value,_=e["evaluate"](records,top=5)
        metrics.append(dict(phase=phase,method=key,mode="top5",time_ms=float(np.median(times[key]))
                            if times[key] else None,**value))
    print(phase, "complete",flush=True)

assert len(target_list)==464 and len(small)==113
original={row["method"]:row for row in json.loads((prev/"summary.json").read_text())["metrics"]
          if row["phase"]=="test" and row["budget"]=="top5"}
for key in keys:
    if key in original:
        assert len(sets[key])==original[key]["hits"] and len(box_sets[key])==original[key]["boxhits"],key

def pairwise(sets,subset=None):
    output=[]
    for a,b in itertools.combinations(keys,2):
        left,right=(sets[a],sets[b]) if subset is None else (sets[a]&subset,sets[b]&subset)
        union=left|right
        output.append(dict(a=a,b=b,both=len(left&right),a_only=len(left-right),b_only=len(right-left),
                           either=len(union),jaccard=len(left&right)/len(union) if union else None))
    return output

def export(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

export("overlap_all_points.csv",pairwise(sets))
export("overlap_smaller_points.csv",pairwise(sets,small))
export("overlap_all_boxes.csv",pairwise(box_sets))
export("label_matches.csv",[dict(**r,**{key:int((r["id"],r["index"]) in sets[key]) for key in keys},
    **{f"box_{key}":int((r["id"],r["index"]) in box_sets[key]) for key in keys}) for r in target_list])
(out/"scale_metrics.json").write_text(json.dumps(metrics,indent=2))
for mode,obs in (("point",sets),("fixed_box",box_sets)):
    window_keys=[f"local_proj{size}" for size in (3,5,7)]
    union=set.union(*(obs[key] for key in window_keys))
    print(mode, "original union",len(union),"all three",len(set.intersection(*(obs[key] for key in window_keys))),
          "smaller union",len(union&small),flush=True)
