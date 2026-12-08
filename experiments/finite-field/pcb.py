"""Run from this directory; argument is the DeepPCB checkout at the pinned commit."""
import csv,hashlib,json,resource,sys,time
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from field import Q,checks,feasible,key,make_index,tolerance
from registration import registration,landmarks,warp
from synthetic import emit

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(".")
OUT=Path("results"); SIZES=(7,9,11,13); POL=("raw","integer","subpixel")
METHODS=("diff","gf_rows","gf_repeat","gf_both","int_both")
AMPS=(-255,-32,-8,8,32,255)
PRIOR=Path("../deeppcb-recheck/source_bundle/prior")
def hashbytes(b):return hashlib.sha256(b).hexdigest()
def read(p):return np.asarray(Image.open(ROOT/"PCBData"/p).convert("L"))


def manifest():
    old=json.loads((PRIOR/"sample.json").read_text())
    used={r["id"] for r in old}
    parts=[]
    for name in ("official_test","official_trainval"):
        for line in (PRIOR/(name+".txt")).read_text().splitlines():
            img,ann=line.split(); base=img[:-4]
            parts.append(dict(id=Path(base).name,group=base.split("/")[0],split=name,
                              template=base+"_temp.jpg",image=base+"_test.jpg",annotation=ann))
    prior_test=[r for r in parts if r["id"] in used and r["split"]=="official_test"]
    seen=set();thumbs=[];rows=[]
    def fingerprint(im):
        return np.array(Image.fromarray(im).resize((32,32),Image.Resampling.BOX)).astype(float)
    for r in prior_test:
        im=read(r["image"]); seen.add(hashbytes(im.tobytes()));thumbs.append(fingerprint(im))
    for role,group,n in [("fit","group00041",12),("cal","group77000",12),("normal","group92000",12),
                         ("test","group12100",8),("test","group12300",8),("test","group90100",8)]:
        split="official_test" if role=="test" else "official_trainval"
        pool=sorted([r for r in parts if r["group"]==group and r["split"]==split and r["id"] not in used],
                    key=lambda r:hashbytes(("257:"+r["id"]).encode()))
        selected=0
        for r in pool:
            im=read(r["image"] if role=="test" else r["template"])
            h=hashbytes(im.tobytes());th=fingerprint(im)
            if h in seen or any(np.abs(th-u).mean()<2 for u in thumbs):continue
            t=read(r["template"])
            rows.append(dict(**r,role=role,decoded_sha256=h,template_sha256=hashbytes(t.tobytes())))
            thumbs.append(th);seen.add(h);selected+=1
            if selected==n:break
        assert selected==n,(group,selected)
    return rows


def repeat(t,ident):
    rng=np.random.default_rng(int(ident))
    # Independent draw per template, same distribution in fit/cal/evaluation.
    dy,dx=rng.choice([-1.5,-1.,-.5,0,.5,1.,1.5],2)
    y=warp(t,dy,dx)+rng.choice([-2,0,2])
    y+=rng.choice([-1,0,1],t.shape,p=[.015,.97,.015])
    return np.clip(np.rint(y),0,255).astype(np.uint8)


def tiles(a,w):
    h,k=(np.array(a.shape)-16)//w
    return a[8:8+h*w,8:8+k*w].reshape(h,w,k,w).transpose(0,2,1,3).reshape(-1,w,w)


def inputs(row):
    t=read(row["template"])
    y=read(row["image"]) if row["role"]=="test" else repeat(t,row["id"])
    return t,y


def predictions(t,y,w,method,entry):
    d=y.astype(np.int16)-t.astype(np.int16)
    blocks=tiles(d,w);nx=(t.shape[1]-16)//w; out=[]
    if method=="diff":
        vals=np.abs(blocks).reshape(-1,w*w)
        order=np.argsort([(i//w-w//2)**2+(i%w-w//2)**2 for i in range(w*w)],kind="stable")
        inds=order[vals[:,order].argmax(axis=1)]
        scores=np.sqrt(np.mean(vals.astype(np.float32)**2,axis=1))
        for k in np.flatnonzero(scores>0):
            p=inds[k];out.append((float(scores[k]),int(8+k%nx*w+p%w),int(8+k//nx*w+p//w)))
    else:
        layout=method.split("_")[1]; finite=method.startswith("gf")
        sig=checks(blocks,layout,finite); base=tiles(t,w).reshape(-1,w*w)
        for k,v in enumerate(sig):
            options=entry.get(key(v))
            if not options or ((),0) in options:continue
            supp={s for s,a in feasible(options,base[k])}
            if not supp:continue
            p=min(supp)[0]
            out.append((1./len(supp),8+k%nx*w+p%w,8+k//nx*w+p//w))
    # Same distance suppression (in pixels) and deterministic tie order for all.
    chosen=[];occupied=set()
    for s,x,z in sorted(out,key=lambda item:(-item[0],item[2],item[1])):
        if (x,z) in occupied:continue
        chosen.append((s,x,z))
        occupied.update((i,j) for i in range(x-5,x+6) for j in range(z-5,z+6))
    return chosen


def match(pts,boxes):
    owner={}
    def visit(i,seen):
        _,x,y=pts[i]
        for j,(a,b,c,d,_) in enumerate(boxes):
            if not(a<=x<c and b<=y<d) or j in seen:continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen):owner[j]=i;return True
        return False
    for i in range(len(pts)):visit(i,set())
    return set(owner)


def overlay(t,y,pts,boxes,path):
    a=np.stack([t,y,y],axis=-1);im=Image.fromarray(a);draw=ImageDraw.Draw(im)
    for x,z,b,c,_ in boxes:draw.rectangle((x,z,b,c),outline="lime",width=2)
    for _,x,z in pts:draw.ellipse((x-4,z-4,x+4,z+4),outline="yellow",width=2)
    im.save(path)


def main():
    OUT.mkdir(exist_ok=True);rows=manifest();emit("manifest.csv",rows)
    normal_states=defaultdict(list);meta=[];audit=[];stored={}
    for r in rows:
        t,y=inputs(r); start=time.perf_counter(); anchors, variants=registration(t,y)
        elapsed=time.perf_counter()-start
        for pol,(q,stats) in variants.items():
            d=q.astype(np.int16)-t.astype(np.int16)
            base=checks(tiles(y.astype(np.int16)-t.astype(np.int16),11))
            change=np.any(checks(tiles(d,11))!=base,axis=1).mean()
            meta.append(dict(id=r["id"],role=r["role"],policy=pol,**stats,
                             pipeline_registration_s=elapsed,syndrome_changed=float(change)))
            if r["role"]=="fit":
                for w in SIZES:normal_states[pol,w].append(checks(tiles(d,w),finite=False))
            if r["role"]=="test":
                after=landmarks(t,q) if stats["accepted"] else anchors
                post={(int(cy),int(cx)):(sy,sx) for cy,cx,_,sy,sx in after}
                for cy,cx,split,sy,sx in anchors:
                    if not split:continue
                    u,v=post[int(cy),int(cx)]
                    audit.append(dict(id=r["id"],policy=pol,y=int(cy),x=int(cx),
                                      before=float(np.hypot(sy,sx)),after=float(np.hypot(u,v))))
        if r["role"]!="fit":stored[r["id"]]=(t,y,variants)
    emit("registration.csv",meta)
    predictions_log=[];summary=[];levels=[];build=[]; annotations={}
    for w in SIZES:
        for pol in POL:
            signed=np.concatenate(normal_states[pol,w]); refbank=tolerance(signed,8)
            for method in METHODS:
                start=time.perf_counter();index=None
                if method!="diff":
                    layout=method.split("_")[1];ff=method.startswith("gf")
                    bank=[(v[:w] if layout=="rows" else np.tile(v[:w],2) if layout=="repeat" else v) for v in refbank]
                    unique={key(v%Q if ff else v):v%Q if ff else v for v in bank}
                    index=make_index(w,layout,ff,list(unique.values()),AMPS,True)
                build.append(dict(w=w,policy=pol,method=method,seconds=time.perf_counter()-start,
                                  keys=len(index or {}),normal_states=len(refbank)))
                pred={};times={}
                for r in rows:
                    if r["role"]=="fit":continue
                    t,y,variants=stored[r["id"]];q=variants[pol][0];start=time.perf_counter()
                    pred[r["id"]]=predictions(t,q,w,method,index)
                    times[r["id"]]=time.perf_counter()-start
                cal=[v[0] for r in rows if r["role"]=="cal" for v in pred[r["id"]]]
                # Highest sensitivity feasible: no more than 6 calibration alarms on 12 frames.
                ordered=sorted(cal,reverse=True)
                cut=float(np.nextafter(ordered[6],np.inf)) if len(ordered)>6 else 0.
                levels.append(dict(w=w,policy=pol,method=method,cut=cut,cal_alerts=sum(v>=cut for v in cal)))
                for role in ("normal","test"):
                    sub=[r for r in rows if r["role"]==role]
                    for op in ("locked","top5"):
                        n=gt=hit=0;clock=[];by=Counter()
                        for r in sub:
                            ident=r["id"];t,y,variants=stored[ident]
                            p=pred[ident][:5] if op=="top5" else [v for v in pred[ident] if v[0]>=cut]
                            if role=="test" and ident not in annotations:
                                annotations[ident]=np.loadtxt(ROOT/"PCBData"/r["annotation"],dtype=int,ndmin=2).tolist()
                            # Predictions are in template coordinates; labels live on the observed query.
                            geometry=variants[pol][1]
                            boxes=[(a-geometry["dx"],b-geometry["dy"],c-geometry["dx"],d-geometry["dy"],cl)
                                   for a,b,c,d,cl in annotations.get(ident,[])]
                            m=match(p,boxes)
                            for j,b in enumerate(boxes):by[str(b[4])+"_total"]+=1;by[str(b[4])+"_hit"]+=int(j in m)
                            gt+=len(boxes);hit+=len(m);n+=len(p);clock.append(times[ident])
                            predictions_log.append(dict(w=w,policy=pol,method=method,role=role,op=op,id=ident,
                                         gt=len(boxes),hits=len(m),alerts=len(p),fn=len(boxes)-len(m),
                                         seconds=times[ident],pts=json.dumps(p) if w==11 else ""))
                            if role=="test" and r==sub[0] and w==11 and method=="gf_both" and op=="top5":
                                overlay(t,variants[pol][0],p,boxes,OUT/("overlay_"+pol+".png"))
                        summary.append(dict(w=w,policy=pol,method=method,role=role,op=op,frames=len(sub),
                              gt=gt,hits=hit,alerts=n,fp_image=(n-hit)/len(sub),recall=hit/gt if gt else "",
                              precision=hit/n if n else "",cpu_wall_ms=1000*np.median(clock),
                              by_class=json.dumps(dict(by),sort_keys=True)))
        print("finished scale",w,flush=True)
    for a in audit:
        boxes=annotations[a["id"]]; a["outside_gt"]=int(all(not(b[0]-15<=a["x"]<=b[2]+15 and b[1]-15<=a["y"]<=b[3]+15) for b in boxes))
    for f,items in [("landmark_audit",audit),("e3",summary),("e3_images",predictions_log),("cutoffs",levels),("index_build",build)]:emit(f+".csv",items)
    (OUT/"memory.json").write_text(json.dumps(dict(process_peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,platform=sys.platform)))
if __name__=="__main__":main()
