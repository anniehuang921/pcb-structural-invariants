"""Second-round DeepPCB paired registration and translation-subspace audit."""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from numpy.lib.stride_tricks import sliding_window_view

parser = argparse.ArgumentParser()
parser.add_argument("first_run", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.first_run.resolve()))
import experiment as first

first.ROOT = args.first_run / "data"
args.output.mkdir(parents=True, exist_ok=False)
MARGIN = 20
BUDGETS = (.5, 2, 5)
CAP = 64
CENTERS = (80, 240, 400, 560)
Y, X = np.indices((640, 640), dtype=np.float32)
GRID = np.clip((np.arange(640, dtype=np.float32) - 80) / 160, 0, 3)
GY, GX = np.meshgrid(GRID, GRID, indexing="ij")
METHODS = ("raw_rms5", "global_rms5", "local_rms3", "local_rms5", "local_rms7",
           "local_proj3", "local_proj5", "local_proj7", "local_svd5")
PRIMARY = ("local_rms5", "local_proj5")


def save_csv(name, rows):
    with (args.output / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def global_shift(t, i):
    ref = t[8:-8:4, 8:-8:4]
    mid_y, mid_x = (n // 2 for n in ref.shape)
    costs = []
    for dy in range(-8, 9):
        for dx in range(-8, 9):
            delta = ref != i[8+dy:632+dy:4, 8+dx:632+dx:4]
            regions = (delta[:mid_y,:mid_x], delta[:mid_y,mid_x:],
                       delta[mid_y:,:mid_x], delta[mid_y:,mid_x:])
            value = np.median([region.mean() for region in regions])
            costs.append((float(value), abs(dx)+abs(dy), dy, dx))
    best = min(costs)
    return (best[2], best[3]) if costs[144][0] - best[0] >= .005 else (0, 0)


def register(t, i):
    dy, dx = global_shift(t, i)
    moved = first.shift(t, dy, dx)
    field = np.zeros((2, 4, 4), dtype=np.float32)
    accepted = 0
    for gy, y in enumerate(CENTERS):
        for gx, x in enumerate(CENTERS):
            roi = moved[y-56:y+56:2, x-56:x+56:2]
            candidates = []
            for sy in range(-3, 4):
                for sx in range(-3, 4):
                    if sx*sx+sy*sy > 9:
                        continue
                    patch = i[y-56+sy:y+56+sy:2, x-56+sx:x+56+sx:2]
                    candidates.append((float((patch != roi).mean()), abs(sx)+abs(sy), sy, sx))
            ranks = sorted(candidates)
            zero = next(cost for cost, _, sy, sx in candidates if (sy, sx) == (0, 0))
            cost, _, sy, sx = ranks[0]
            if zero-cost >= .005 and ranks[1][0]-cost >= .002:
                field[:, gy, gx] = sy, sx
                accepted += 1
    fy, fx = (ndi.map_coordinates(k, (GY, GX), order=1, mode="nearest") for k in field)
    corrected = ndi.map_coordinates(moved, (Y-fy, X-fx), order=0, mode="nearest")
    return moved, corrected, (dy, dx), field, accepted


def roi(shape, boxes, pad):
    allowed = np.zeros(shape, dtype=bool)
    allowed[MARGIN:-MARGIN, MARGIN:-MARGIN] = True
    for x1,y1,x2,y2,_ in boxes:
        allowed[max(0,y1-pad):y2+pad, max(0,x1-pad):x2+pad] = False
    return allowed


def mean(a, size):
    return ndi.uniform_filter(a, size=size, mode="nearest")


def maps(t, i, size, gradient=False, basis=None):
    d = i.astype(np.float64) - t
    energy = mean(d*d, size)
    if gradient:
        template = t.astype(np.float64)
        gx = (first.shift(template, 0, -1)-first.shift(template, 0, 1))/2
        gy = (first.shift(template, -1, 0)-first.shift(template, 1, 0))/2
        a = mean(gx*gx, size) + .25/(size*size)
        b = mean(gx*gy, size)
        c = mean(gy*gy, size) + .25/(size*size)
        u, v = mean(d*gx, size), mean(d*gy, size)
        ax, ay = (c*u-b*v)/(a*c-b*b), (a*v-b*u)/(a*c-b*b)
        # Unregularized residual evaluated at the ridge coefficients.
        energy -= u*ax + v*ay + .25/(size*size)*(ax*ax+ay*ay)
    if basis is not None:
        for vector in basis:
            response = ndi.correlate(d, vector.reshape(size,size), mode="nearest")
            energy -= (response*response)/(size*size)
    return np.sqrt(np.maximum(energy, 0))


def peaks(field):
    f = np.round(field[MARGIN:-MARGIN, MARGIN:-MARGIN], 6)
    indices = np.flatnonzero((f > 0) & (f == ndi.maximum_filter(f, size=7, mode="nearest")))
    scores = f.ravel()[indices]
    order = np.argsort(-scores, kind="stable")
    blocked = np.zeros(f.shape, dtype=bool)
    chosen = []
    for index in order:
        y, x = divmod(int(indices[index]), f.shape[1])
        if blocked[y, x]:
            continue
        chosen.append((int(x+MARGIN), int(y+MARGIN), float(scores[index])))
        if len(chosen) == CAP:
            break
        blocked[max(0,y-9):y+10, max(0,x-9):x+10] = True
    return chosen


def matched_prefix(peaks_xy, boxes):
    x = np.asarray([k[0] for k in peaks_xy])[:,None]
    y = np.asarray([k[1] for k in peaks_xy])[:,None]
    valid = (x >= boxes[:,0]) & (x < boxes[:,2]) & (y >= boxes[:,1]) & (y < boxes[:,3])
    edges = [np.flatnonzero(row).tolist() for row in valid]
    owner = np.full(len(boxes), -1, dtype=int)

    def extend(j, seen):
        for b in edges[j]:
            if b in seen:
                continue
            seen.add(b)
            if owner[b] == -1 or extend(owner[b], seen):
                owner[b] = j
                return True
        return False

    out = np.zeros((len(peaks_xy)+1, len(boxes)), dtype=bool)
    for j in range(len(peaks_xy)):
        extend(j, set())
        out[j+1] = owner >= 0
    return out


def record(row, method, field, boxes):
    chosen = peaks(field)
    matched = matched_prefix(chosen, boxes)
    return dict(id=row["id"], group=row["group"], method=method,
                scores=np.asarray([p[2] for p in chosen]), candidates=chosen, matches=matched, boxes=boxes)


def score_all(r, t, i, b, g, l, basis, timing):
    params = (("raw_rms5", t, 5, False, None), ("global_rms5", g, 5, False, None),
              ("local_rms3", l, 3, False, None), ("local_rms5", l, 5, False, None),
              ("local_rms7", l, 7, False, None), ("local_proj3", l, 3, True, None),
              ("local_proj5", l, 5, True, None), ("local_proj7", l, 7, True, None),
              ("local_svd5", l, 5, False, basis))
    out = []
    for k, tpl, size, grad, directions in params:
        start = time.perf_counter()
        field = maps(tpl,i,size,grad,directions)
        timing[k].append((time.perf_counter()-start)*1000)
        out.append(record(r,k,field,b))
    return out


def fit_basis(records):
    total = np.zeros((25, 25))
    rng = np.random.default_rng(20261207)
    for r in records:
        t, i, b = first.read_record(r)
        _, local, _, _, _ = register(t,i)
        allowed = ndi.minimum_filter(roi(i.shape,b,12), size=5)
        ys, xs = np.nonzero(allowed)
        take = rng.choice(len(ys), size=min(1024,len(ys)), replace=False)
        d = i.astype(np.float64)-local
        patch = sliding_window_view(d,(5,5))[ys[take]-2,xs[take]-2].reshape(-1,25)
        total += np.einsum("ni,nj->ij", patch, patch, optimize=False) / len(take)
    vals, vectors = np.linalg.eigh(total/len(records))
    return vectors[:,-2:].T, vals


def curve(records):
    events = []
    for r in records:
        h = r["matches"].sum(axis=1)
        events.extend(zip(r["scores"], np.diff(h)))
    events.sort(key=lambda v:-v[0])
    hits = count = 0
    grid = [(None,0,0.)]
    for cut, batch in itertools.groupby(events,key=lambda v:v[0]):
        for _, hit in batch:
            count += 1
            hits += int(hit)
        grid.append((float(cut),hits,(count-hits)/len(records)))
    return grid


def best(grid, budget):
    return max((v for v in grid if v[2]<=budget),
               key=lambda v:(v[1],-v[2],float("inf") if v[0] is None else v[0]))


def evaluate(records, cutoff=None, top=None):
    hits = total = fp = boxhits = 0
    bands = np.zeros((3,2), dtype=int)
    types = np.zeros((6,2), dtype=int)
    results = []
    for r in records:
        if top is not None:
            n = min(top,len(r["scores"]))
        else:
            n = int((r["scores"]>=cutoff).sum()) if cutoff is not None else 0
        h = r["matches"][n]
        b = r["boxes"]
        area = (b[:,2]-b[:,0])*(b[:,3]-b[:,1])
        group = np.searchsorted([1024,4096], area)
        for j in range(3):
            bands[j] += [np.count_nonzero(h & (group==j)), np.count_nonzero(group==j)]
        for j in range(6):
            types[j] += [np.count_nonzero(h & (b[:,4]==j+1)), np.count_nonzero(b[:,4]==j+1)]
        xy = np.asarray([p[:2] for p in r["candidates"][:n]],dtype=int).reshape(-1,2)
        box_hit = len(first.match(np.c_[xy-20,xy+20],b[:,:4],.33))
        found = int(h.sum())
        hits += found
        boxhits += box_hit
        total += len(h)
        fp += n-found
        results.append(dict(id=r["id"],group=r["group"],hits=found,truth=len(h),fp=n-found,
                            proposals=n,box_hits=box_hit))
    return dict(hits=hits, total=total, recall=hits/total if total else None, frames=len(records),
                fp_per_image=fp/len(records), boxhits=boxhits, bands=bands.tolist(), types=types.tolist(),
                alarm=float(np.mean([row["proposals"]>0 for row in results]))), results


def bootstrap(a,b):
    rng = np.random.default_rng(20261207)
    base = {r["id"]:r for r in a}
    groups = collections.defaultdict(list)
    for q in b:
        p = base[q["id"]]
        groups[q["group"]].append([q["hits"]-p["hits"],p["truth"],q["fp"]-p["fp"]])
    aggregate = np.zeros((2000,3))
    totals = {}
    for key, values in groups.items():
        z = np.asarray(values)
        aggregate += z[rng.integers(0,len(z),(2000,len(z)))].sum(axis=1)
        totals[key] = z.sum(axis=0).tolist()
    return dict(recall_ci=np.quantile(aggregate[:,0]/aggregate[:,1],[.025,.975]).tolist(),
                fp_ci=np.quantile(aggregate[:,2]/len(a),[.025,.975]).tolist(),
                group_deltas=totals)


def audit_landmarks(registered):
    measures = [[],[],[]]
    with (args.first_run/"results_final/alignment_landmarks.csv").open() as handle:
        landmarks = list(csv.DictReader(handle))
    for row in landmarks:
        if row["pair"] not in registered:
            continue
        (dy,dx), local = registered[row["pair"]]
        y,x = int(row["y"]), int(row["x"])
        obs = np.array([int(row["dy"]),int(row["dx"])])
        position = np.clip((np.array([[y+dy],[x+dx]],dtype=float)-80)/160,0,3)
        estimated = np.array([dy,dx])+np.array([ndi.map_coordinates(k,position,order=1)[0] for k in local])
        for method,v in enumerate((obs,obs-[dy,dx],obs-estimated)):
            measures[method].append(float(np.linalg.norm(v)))
    return [{"n":len(v),"p90":float(np.quantile(v,.9,method="higher")),
             "coverage_3":float(np.mean(np.asarray(v)<=3))} for v in measures]


def stress(rows, cuts, basis):
    chosen = []
    for _, group in itertools.groupby(sorted(rows,key=lambda r:(r["group"],r["id"])),key=lambda r:r["group"]):
        chosen.extend(list(group)[:3])
    ds = [(r,first.read_record(r)) for r in chosen]
    log = []
    for size in (0,1,3,5):
        packs = collections.defaultdict(list)
        for r,(t,i,b) in ds:
            for dy,dx in ([(0,0)] if size==0 else [(size*y,size*x) for y,x in first.SHIFTS]):
                for kind,image,boxes in (("native",i,b),("pure",t,np.empty((0,5),dtype=int))):
                    moved = first.shift(image,dy,dx)
                    truth = boxes + [dx,dy,dx,dy,0]
                    _, local, gs, _, _ = register(t,moved)
                    truth = truth[(truth[:,2]>MARGIN)&(truth[:,3]>MARGIN)&
                                  (truth[:,0]<640-MARGIN)&(truth[:,1]<640-MARGIN)]
                    specs = (("raw_rms5",t,False,None),("local_rms5",local,False,None),
                             ("local_proj5",local,True,None),("local_svd5",local,False,basis))
                    for k, reference, grad, directions in specs:
                        packs[k,kind].append(record(r,k,maps(reference,moved,5,grad,directions),truth))
                    if kind=="pure":
                        log.append(dict(shift=size,kind="recovery",method="global",
                                        expected_dy=dy,expected_dx=dx,observed_dy=gs[0],observed_dx=gs[1]))
        for (k,kind), rec in sorted(packs.items()):
            if cuts[k] is not None:
                s,_ = evaluate(rec,cuts[k])
                log.append(dict(shift=size,kind=kind,method=k,setting="locked_2",**s))
            s,_ = evaluate(rec,top=5)
            log.append(dict(shift=size,kind=kind,method=k,setting="exploratory_top5",**s))
        print("stress",size,flush=True)
    return log


def main():
    manifest = json.loads((args.first_run/"sample.json").read_text())
    train = [r for r in manifest if r["group"]=="group77000" and r["role"]=="validation"]
    val = [r for r in manifest if r["group"]=="group92000" and r["role"]=="validation"]
    test = [r for r in manifest if r["role"]=="test"]
    assert len(train)==len(val)==20 and len(test)==74
    assert not (({r["group"] for r in train+val}) & {r["group"] for r in test})
    basis, eigen = fit_basis(train)
    timings = collections.defaultdict(list)
    registered = {}
    registration = []
    saved = []
    curves = []
    points = []
    candidates = []
    summary = dict(protocol_sha256=hashlib.sha256(Path(__file__).with_name("DeepPCB_Experiment_Design.md").read_bytes()).hexdigest(),
                   fit_ids=[r["id"] for r in train],validation_ids=[r["id"] for r in val],
                   test_ids=[r["id"] for r in test],normal_eigenvalues=eigen.tolist())
    config = {}
    test_primary = {}
    test_top5 = {}
    for phase, records in (("validation",val),("test",test)):
        pack = {k:[] for k in METHODS}
        for r in records:
            t, i, b = first.read_record(r)
            start = time.perf_counter()
            g, l, dz, field, accepted = register(t,i)
            timings["registration"].append((time.perf_counter()-start)*1000)
            registered[r["id"]] = (dz,field)
            valid = roi(t.shape,b,12)
            registration.append(dict(role=phase,id=r["id"],group=r["group"],dy=dz[0],dx=dz[1],
                                     accepted=accepted,raw=float((i[valid]!=t[valid]).mean()),
                                     global_error=float((i[valid]!=g[valid]).mean()),
                                     local=float((i[valid]!=l[valid]).mean())))
            b = b[(b[:,2]>MARGIN)&(b[:,3]>MARGIN)&(b[:,0]<640-MARGIN)&(b[:,1]<640-MARGIN)]
            for scored in score_all(r,t,i,b,g,l,basis,timings):
                k = scored["method"]
                pack[k].append(scored)
                for rank,(x,y,score) in enumerate(scored["candidates"],1):
                    candidates.append(dict(phase=phase,id=r["id"],group=r["group"],method=k,rank=rank,x=x,y=y,score=score))
        for k, rec in pack.items():
            grid = curve(rec)
            curves.extend(dict(phase=phase,method=k,cut=cut,hits=h,fp_per_image=fp) for cut,h,fp in grid)
            if phase=="validation":
                config[k] = {}
            for budget in BUDGETS:
                if phase=="validation":
                    cut,h,fp = best(grid,budget)
                    config[k][str(budget)] = cut if h else None
                cut = config[k][str(budget)]
                out, byimage = evaluate(rec,cut)
                descriptive_cut,descriptive_hits,descriptive_fp = best(grid,budget)
                saved.append(dict(phase=phase,method=k,budget=budget,threshold=cut,
                                  descriptive_hits=descriptive_hits,descriptive_fp=descriptive_fp,**out))
                if phase=="test" and budget==2:
                    test_primary[k] = byimage
                points.extend(dict(phase=phase,method=k,budget=budget,**row) for row in byimage)
            out, details = evaluate(rec,top=5)
            if phase=="test":
                test_top5[k] = details
            saved.append(dict(phase=phase,method=k,budget="top5",threshold=None,
                              descriptive_hits=None,descriptive_fp=None,**out))
        if phase=="validation":
            (args.output/"thresholds.json").write_text(json.dumps(config,indent=2))
        print(phase,"done",flush=True)
    summary.update(metrics=saved,landmarks=audit_landmarks(registered),
                   registration_mean={p:{k:float(np.mean([r[k] for r in registration if r["role"]==p]))
                                         for k in ("raw","global_error","local","accepted")} for p in ("validation","test")},
                   paired=bootstrap(*(test_primary[m] for m in PRIMARY))
                   if all(config[m]["2"] is not None for m in PRIMARY) else None,
                   paired_top5=bootstrap(*(test_top5[m] for m in PRIMARY)),
                   timing_ms={m:float(np.median(v)) for m,v in timings.items()})
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2))
    save_csv("registration.csv",registration)
    save_csv("curves.csv",curves)
    save_csv("per_image.csv",points)
    save_csv("candidates.csv",candidates)
    (args.output/"stress.json").write_text(json.dumps(stress(test,{k:v["2"] for k,v in config.items()},basis),indent=2))
    print("complete",flush=True)


if __name__ == "__main__":
    main()
