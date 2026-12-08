"""DeepPCB official-blob sample experiment, with disjoint directory groups."""
import collections
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from numpy.lib.stride_tricks import sliding_window_view as windows

from model import sparse_rows

ROOT = Path("data")
OUT = Path("results_final")
SEED = 20261205
SHIFTS = ((0, 1), (0, -1), (1, 0), (-1, 0))
SIZES = (3, 5, 7)
NAMES = ("abs_xor", "abs_mean3", "diagonal3", "sparse3", "minor3", "general3",
         "minor5", "general5", "minor7", "general7")
SMALL = 256
NEAR_SMALL = 1024
FROC_BUDGETS = (.5, 1, 2, 5, 10, 20)
MARGIN = 3
STRUCTURE = np.ones((3, 3), dtype=bool)


def csv_save(name, rows):
    if rows:
        with (OUT/f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def load(path):
    with Image.open(ROOT/path) as im:
        gray = np.asarray(im.convert("L"))
    assert gray.shape == (640, 640)
    return gray


def read_record(row):
    t = load(row["template"]) >= 128
    if row["role"] == "fit":
        return t, None, None
    i = load(row["image"]) >= 128
    b = np.loadtxt(ROOT/row["annotation"], dtype=int, ndmin=2)
    assert b.shape[1] == 5 and np.all(b[:, :2] < b[:, 2:4]) and np.all((b[:,4]>=1)&(b[:,4]<=6))
    return t, i, b


def ground(boxes, shape, margin=MARGIN):
    a = boxes[:, :4].copy()
    widths = a[:, 2:] - a[:, :2]
    sizes = widths[:, 0] * widths[:, 1]
    limit = np.array(shape[::-1]) - margin
    a[:, :2] = np.maximum(a[:, :2], margin)
    a[:, 2:4] = np.minimum(a[:, 2:4], limit)
    keep = (a[:, :2] < a[:, 2:]).all(axis=1)
    return a[keep], sizes[keep], int((~keep).sum())


def data_audit(rows):
    exact, signatures = {}, []
    result = collections.defaultdict(collections.Counter)
    refs = collections.defaultdict(list)
    for row in rows:
        role = row["role"]
        refs[role].append(row)
        t = load(row["template"])
        for file, gray in [(row["template"], t)]+([] if role=="fit" else [(row["image"],load(row["image"]))]):
            digest = hashlib.sha256(gray.tobytes()).hexdigest()
            if digest in exact and exact[digest] != role:
                raise ValueError("Exact image crosses split: "+file)
            exact[digest] = role
            result[role]["images"]+=1
            result[role]["gray_pixels"]+=int(np.count_nonzero((gray!=0)&(gray!=255)))
            with Image.open(ROOT/file) as im:
                small = np.array(im.convert("L").resize((32,32),Image.Resampling.BOX)) >= 128
            signatures.append((role,file,small.ravel()))
        if role != "fit":
            _,_,boxes = read_record(row)
            _,sizes,dropped=ground(boxes,t.shape)
            tiny=int((sizes<=SMALL).sum())
            result[role].update({"images_with_small": int(tiny>0), "boxes": len(sizes), "small":tiny, "outside":dropped})
    masks=np.stack([r[2] for r in signatures])
    roles=np.array([r[0] for r in signatures])
    near=[]
    for j,(role,file,mask) in enumerate(signatures):
        d=np.count_nonzero(masks[:j]!=mask,axis=1)
        for idx in np.flatnonzero((roles[:j]!=role)&(d<=int(1024*.02))):
            near.append([signatures[idx][1],file,int(d[idx])])
    return result,refs,near


def registration_audit(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    landmarks = []
    radius, reach = 12, 8
    shift_windows = radius+reach
    for group, members in sorted(groups.items()):
        accepted = 0
        for row in members:
            template, image, boxes = read_record(row)
            pair = []
            occupied = []
            quality = []
            for y in range(50,591,36):
                for x in range(50,591,36):
                    if any(a-shift_windows<=x<=c+shift_windows and b-shift_windows<=y<=d+shift_windows
                           for a,b,c,d,_ in boxes):
                        continue
                    patch=template[y-radius:y+radius+1,x-radius:x+radius+1]
                    gx=np.count_nonzero(patch[:,1:]!=patch[:,:-1])
                    gy=np.count_nonzero(patch[1:,:]!=patch[:-1,:])
                    if min(gx,gy)>=8:
                        quality.append((min(gx,gy),y,x))
            for _,y,x in sorted(quality,reverse=True):
                if any((y-yy)**2+(x-xx)**2<70**2 for yy,xx in occupied):
                    continue
                patch=template[y-radius:y+radius+1,x-radius:x+radius+1]
                expanded=image[y-shift_windows:y+shift_windows+1,x-shift_windows:x+shift_windows+1]
                mismatch=np.mean(windows(expanded,patch.shape)!=patch,axis=(-1,-2))
                best=np.unravel_index(mismatch.argmin(),mismatch.shape)
                two=np.partition(mismatch.ravel(),1)[:2]
                dy,dx=(int(k-reach) for k in best)
                if max(abs(dx),abs(dy))==reach or two[0]>.20 or two[1]-two[0]<.005:
                    continue
                pair.append(dict(group=group, pair=row["id"], x=x,y=y,dx=dx,dy=dy,
                                 magnitude=float(np.hypot(dx,dy)), mismatch=float(two[0]),zero_mismatch=float(mismatch[reach,reach])))
                occupied.append((y,x))
                if len(pair)==5:
                    break
            if len(pair)==5:
                landmarks.extend(pair)
                accepted+=1
            if accepted==4:
                break
    csv_save("alignment_landmarks",landmarks)
    dist=np.array([d["magnitude"] for d in landmarks])
    coverage=[float(np.mean(dist<=k)) for k in range(1,6)]
    return dict(pairs=len({r['pair'] for r in landmarks}), landmarks=len(dist),
                p90=float(np.quantile(dist,.9,method="higher")), coverage=coverage,
                min_px=next((i for i,v in enumerate(coverage,1) if v>=.9),None),
                group_coverage={g:[float(np.mean([m["magnitude"]<=k for m in landmarks if m["group"]==g])) for k in range(1,6)]
                                for g in sorted({r["group"] for r in landmarks})})


def shift(a,dy,dx):
    # Wrapped margins are excluded by each protocol's shared ROI.
    return np.roll(a,(dy,dx),axis=(0,1))


def fit_operators(rows):
    rng=np.random.default_rng(SEED)
    moments={s:[np.zeros((s*s,s*s)),np.zeros((s*s,s*s)),0,0] for s in SIZES}
    per_group=collections.Counter(r["group"] for r in rows)
    for row in rows:
        temp,_,_=read_record(row)
        t=temp.astype(np.float32)
        near=ndi.maximum_filter(temp,size=3)!=ndi.minimum_filter(temp,size=3)
        near[:8]=near[-8:]=False
        near[:,:8]=near[:,-8:]=False
        interior=np.zeros_like(temp)
        interior[8:-8,8:-8]=True
        ys,xs=np.concatenate([np.argwhere(mask)[rng.choice(mask.sum(),128,replace=False)]
                              for mask in (near,interior&~near)]).T
        shifted=[shift(t,dy,dx)-t for dy,dx in SHIFTS]
        synthetic=[]
        for yy,xx in zip(ys[:128],xs[:128]):
            horizontal=bool(rng.integers(2))
            width=int(rng.integers(1,3))
            hh,ww=(width,3) if horizontal else (3,width)
            z=np.zeros((7,7),dtype=np.float32)
            local=t[yy-3:yy+4,xx-3:xx+4]
            section=np.s_[3-hh//2:3-hh//2+hh,3-ww//2:3-ww//2+ww]
            z[section]=(0 if temp[yy,xx] else 1)-local[section]
            synthetic.append(z)
        for size in SIZES:
            half=size//2
            normal=np.concatenate([windows(a,(size,size))[ys-half,xs-half].reshape(-1,size*size) for a in shifted])
            defect=np.stack(synthetic)[:,3-half:4+half,3-half:4+half].reshape(-1,size*size)
            weight=1/per_group[row["group"]]
            item=moments[size]
            item[0]+=weight*np.einsum("ni,nj->ij",normal,normal,optimize=False)
            item[1]+=weight*np.einsum("ni,nj->ij",defect,defect,optimize=False)
            item[2]+=weight*len(normal)
            item[3]+=weight*len(defect)
    ops={}
    spectra={}
    for size,(cn,cd,n,k) in moments.items():
        cn/=n
        cd/=k
        p=size*size
        basis=np.linalg.qr(np.eye(p)[:,:-1]-np.eye(p)[:,[-1]])[0]
        rho=max(.05*np.trace(cn)/p,.0001)
        n0=np.einsum("ia,ij,jb->ab",basis,cn,basis)
        d0=np.einsum("ia,ij,jb->ab",basis,cd,basis)
        lam, v=eigh(n0)
        generalized, w=eigh(d0,n0+rho*np.eye(p-1))
        for label,rows in [(f"minor{size}",np.einsum("ia,ar->ri",basis,v[:,:3])),(f"general{size}",np.einsum("ia,ar->ri",basis,w[:,-3:])),
                           *([("sparse3",sparse_rows(cn,4,False,False)),("diagonal3",np.eye(9))] if size==3 else [])]:
            rows/=np.linalg.norm(rows,axis=1,keepdims=True)
            denom=np.sqrt(np.einsum("ri,ij,rj->r",rows,cn,rows)+rho)
            ops[label]=(rows/denom[:,None]).astype(np.float32).reshape(-1,size,size)
            spectral_err=float(np.max(np.abs(np.einsum("ij,jr->ir",d0,w)-np.einsum("ij,jr->ir",n0+rho*np.eye(p-1),w*generalized))))
            spectra[label]={"rows":rows.tolist(),"scales":denom.tolist(),"normal":lam.tolist(),
                            "generalized":generalized.tolist(),"eigen_error":spectral_err,"rho":rho}
            if label!="diagonal3":
                assert np.max(np.abs(rows.sum(axis=1)))<1e-9 and np.linalg.matrix_rank(rows)==3
            assert spectral_err<1e-8
    return ops,spectra


def score(d, name, operators, margin):
    if name=="abs_xor":
        full=np.abs(d)
    elif name=="abs_mean3":
        full=ndi.uniform_filter(np.abs(d),size=3)
    else:
        full=np.zeros_like(d)
        for kernel in operators[name]:
            value=np.abs(ndi.correlate(d,kernel,mode="constant",cval=0))
            np.maximum(full,value,out=full)
    return np.round(full[margin:-margin,margin:-margin],6)


def boxes_at(field,cutoff,margin):
    labels,_=ndi.label(field>=cutoff,structure=STRUCTURE)
    objects=ndi.find_objects(labels)
    return np.array([(x.start+margin,y.start+margin,x.stop+margin,y.stop+margin) for y,x in objects],
                    dtype=int).reshape(-1,4)


def match(pred, gt, threshold):
    if len(pred)==0 or len(gt)==0:
        return np.array([],dtype=int)
    l=np.maximum(pred[:,None,:2],gt[None,:,:2])
    h=np.minimum(pred[:,None,2:],gt[None,:,2:])
    overlap=np.maximum(h-l,0).prod(axis=2)
    union=(pred[:,2:]-pred[:,:2]).prod(axis=1)[:,None]+(gt[:,2:]-gt[:,:2]).prod(axis=1)-overlap
    iou=overlap/union
    valid=iou>threshold if threshold==.33 else iou>=threshold
    keep=valid.any(axis=1)
    if not keep.any():
        return np.array([],dtype=int)
    v=valid[keep]
    a,b=linear_sum_assignment(np.where(v,len(gt)+1+iou[keep],0),maximize=True)
    return b[v[a,b]]


def counts(field, cutoff, gt, size, margin=MARGIN, iou=.33):
    pred=boxes_at(field,cutoff,margin)
    hit=match(pred,gt,iou)
    return np.array([(size[hit]<=SMALL).sum(),len(hit),len(pred)-len(hit),len(pred),np.count_nonzero((size[hit]>SMALL)&(size[hit]<=NEAR_SMALL))],dtype=int)


def report(c, ni, ng, ns, nm):
    return dict(small_hits=int(c[0]),all_hits=int(c[1]),fp=int(c[2]),predicted=int(c[3]),
                small=int(ns),all=int(ng),images=ni,small_recall=float(c[0]/ns) if ns else None,
                medium_hits=int(c[4]),medium=int(nm),medium_recall=float(c[4]/nm) if nm else None,
                recall=float(c[1]/ng) if ng else None,fp_per_image=float(c[2]/ni))


def evaluation(part, cache, operators, thresholds=None):
    aggregate={}
    curve_records=[]
    points=[]
    speed={}
    for name in NAMES:
        fields=[]
        times=[]
        for row,(t,i,b) in cache:
            d=i.astype(np.float32)-t
            if name=="abs_xor":
                assert np.array_equal(np.abs(d),t^i)
            start=time.perf_counter()
            f=score(d,name,operators,MARGIN)
            times.append((time.perf_counter()-start)*1000)
            gt,sz,_=ground(b,t.shape)
            fields.append((row,f,gt,sz))
        n=len(fields)
        total=sum(len(f[3]) for f in fields)
        small=sum((f[3]<=SMALL).sum() for f in fields)
        medium=sum(((f[3]>SMALL)&(f[3]<=NEAR_SMALL)).sum() for f in fields)
        if thresholds is None:
            values=np.concatenate([f[1][::5,::5].ravel() for f in fields])
            positive=values[values>0]
            cuts=np.unique(np.r_[np.quantile(positive,np.linspace(0,1,24)) if len(positive) else [],
                                min(1e-6,positive.min()) if len(positive) else 1e-6,
                                max(f[1].max() for f in fields),1e12])
        else:
            cuts,selected=thresholds[name]
        tall=[]
        for cut in cuts:
            m=sum((counts(f,cut,g,s) for _,f,g,s in fields),start=np.zeros(5,dtype=int))
            tall.append(report(m,n,total,small,medium))
            curve_records.append(dict(method=name,threshold=float(cut),**tall[-1]))
        if thresholds is None:
            selected=max((j for j,r in enumerate(tall) if r["fp_per_image"]<=.5),
                         key=lambda j:(tall[j]["small_hits"] if small else tall[j]["all_hits"],cuts[j]))
        main=tall[selected]
        second=np.zeros(5,dtype=int)
        for row,f,g,s in fields:
            a=counts(f,cuts[selected],g,s)
            second+=counts(f,cuts[selected],g,s,iou=.5)
            points.append(dict(method=name,id=row["id"],group=row["group"],small_hit=int(a[0]),all_hit=int(a[1]),
                               fp=int(a[2]),small=int((s<=SMALL).sum()),all=len(s),
                               medium_hit=int(a[4]),medium=int(((s>SMALL)&(s<=NEAR_SMALL)).sum())))
        match_half=report(second,n,total,small,medium)
        frontier={}
        for budget in FROC_BUDGETS:
            best=max((j for j,r in enumerate(tall) if r["fp_per_image"]<=budget),
                     key=lambda j:(tall[j]["small_hits"] if small else tall[j]["all_hits"],cuts[j]))
            frontier[str(budget)]=dict(threshold=float(cuts[best]),**tall[best])
        aggregate[name]=dict(threshold=float(cuts[selected]),**main,iou50=match_half,frontier=frontier)
        speed[name]=np.quantile(times,[.5,.95]).tolist()
        if thresholds is None:
            aggregate[name]["cuts"]=[float(x) for x in cuts]
        print(part,name,"tiny",main["small_hits"],"/",small,"all",main["all_hits"],"/",total,"fp/i",round(main["fp_per_image"],3),flush=True)
    csv_save(part+"_curves",curve_records)
    csv_save(part+"_per_image",points)
    return aggregate,speed,points


def stress_test(cache,operators,selected,methods):
    results=[]
    # Preserve real defect boxes under each added translation. Pair with a clean shifted template.
    margin=8
    for k in range(6):
        shifts=((0,0),) if not k else tuple((k*x,k*y) for x,y in SHIFTS)
        for name in methods:
            a_total=np.zeros(5,dtype=int)
            pure_fp=alarm=denom=total=medium=0
            n=0
            for row,(t,i,b) in cache:
                tt=t.astype(np.float32)
                ii=i.astype(np.float32)
                cutoff=selected[name]["threshold"]
                for dy,dx in shifts:
                    clean=score(shift(tt,dy,dx)-tt,name,operators,margin)
                    fp=len(boxes_at(clean,cutoff,margin))
                    pure_fp+=fp
                    alarm+=int(fp>0)
                    transformed=b+np.array([dx,dy,dx,dy,0])
                    g,s,_=ground(transformed,t.shape,margin)
                    field=score(shift(ii,dy,dx)-tt,name,operators,margin)
                    a_total+=counts(field,cutoff,g,s,margin)
                    denom+=int((s<=SMALL).sum())
                    total+=len(s)
                    medium+=int(((s>SMALL)&(s<=NEAR_SMALL)).sum())
                    n+=1
            results.append(dict(method=name,shift_px=k,conditions=n,small_hits=int(a_total[0]),
                                small=denom,small_recall=float(a_total[0]/denom) if denom else None,
                                all_hits=int(a_total[1]),all=total,all_recall=float(a_total[1]/total),
                                medium_hits=int(a_total[4]),medium=medium,medium_recall=float(a_total[4]/medium) if medium else None,
                                paired_fp_per_image=float(a_total[2]/n),
                                synthetic_normal_candidates_per_image=pure_fp/n,
                                synthetic_normal_alarm_rate=alarm/n))
            print("stress",k,name,results[-1]["all_recall"],flush=True)
    csv_save("stress",results)
    return results


def mechanism(cache,ops):
    # Place one held-out 3-pixel-wide edit at a deterministic edge location for each polarity.
    rows=[]
    rng=np.random.default_rng(SEED+1)
    for row,(t,_,_) in cache:
        for copper in (True,False):
            edge=ndi.minimum_filter(t,size=3)!=ndi.maximum_filter(t,size=3)
            mask=(t==copper)&edge
            mask[:15]=mask[-15:]=False
            mask[:,:15]=mask[:,-15:]=False
            y,x=np.argwhere(mask)[rng.integers(mask.sum())]
            crop=t[y-10:y+11,x-10:x+11].astype(np.float32)
            defect=crop.copy()
            defect[9:12,9:12]=float(not copper)
            for method in ("abs_xor","sparse3","minor3","general3","minor5","general5","minor7","general7"):
                def region(a):
                    return float(score(a-crop,method,ops,3)[6:9,6:9].max())
                effect=region(defect)
                nuisance=max(region(shift(crop,dy,dx)) for dy,dx in SHIFTS)
                rows.append(dict(id=row["id"],method=method,kind="notch" if copper else "addition",
                                 defect_score=effect,max_normal_shift_score=nuisance,
                                 win=1 if effect>nuisance else (.5 if effect==nuisance else 0)))
    csv_save("mechanism",rows)
    return {name:float(np.mean([r["win"] for r in rows if r["method"]==name]))
            for name in sorted({r["method"] for r in rows})}


def group_bootstrap(points,a,b):
    def data(method):
        groups=collections.defaultdict(lambda:np.zeros(3,dtype=int))
        for r in points:
            if r["method"]==method:
                groups[r["group"]]+=np.array([r["all_hit"],r["all"],r["fp"]])
        return np.stack([groups[k] for k in sorted(groups)])
    A,B=data(a),data(b)
    sample=np.random.default_rng(SEED).integers(len(A),size=(2000,len(A)))
    x,y=A[sample].sum(axis=1),B[sample].sum(axis=1)
    valid=x[:,1]>0
    return np.quantile(x[valid,0]/x[valid,1]-y[valid,0]/y[valid,1],[.025,.975]).tolist()


def main():
    OUT.mkdir(exist_ok=True)
    records=json.loads(Path("sample.json").read_text())
    dataset, refs, near=data_audit(records)
    assert not near,near[:10]
    alignment=registration_audit(refs["validation"]+refs["test"])
    print("audit",dataset,alignment,flush=True)
    ops,spectra=fit_operators(refs["fit"])
    (OUT/"operators.json").write_text(json.dumps(spectra,indent=2))
    valid=[(row,read_record(row)) for row in refs["validation"]]
    test=[(row,read_record(row)) for row in refs["test"]]
    mechanism_metrics=mechanism(valid,ops)
    val, _, _=evaluation("validation",valid,ops)
    cutoffs={k:(v["cuts"],v["cuts"].index(v["threshold"])) for k,v in val.items()}
    candidates=[k for k in NAMES if k.startswith("general")]
    best=max(candidates,key=lambda k:((val[k]["small_hits"] if val[k]["small"] else val[k]["all_hits"]),-val[k]["fp"],-int(k[-1])))
    config=dict(thresholds=cutoffs,selected_generalized=best,seed=SEED,
                note="Group-disjoint sampled exploratory benchmark, no physical board provenance")
    (OUT/"frozen_config.json").write_text(json.dumps(config,indent=2))
    result,speed,points=evaluation("test",test,ops,cutoffs)
    ci=group_bootstrap(points,best,"abs_xor")
    summary=dict(dataset=dataset,near_duplicate_screen_count=len(near),alignment=alignment,
                 operators_tested=NAMES,validation=val,test=result,cpu_ms_p50_p95=speed,
                 selected_generalized=best,bootstrap_vs_abs_group_CI95=ci,mechanism=mechanism_metrics,
                 runtime=dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    stress_selected={k:v["frontier"]["5"] for k,v in val.items()}
    stress=stress_test(test,ops,stress_selected,("abs_xor","abs_mean3",best))
    summary["stress_validation_thresholds"]={k:v["threshold"] for k,v in stress_selected.items()}
    summary["stress_threshold_selection_budget"]=5
    summary["stress"]=stress
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
