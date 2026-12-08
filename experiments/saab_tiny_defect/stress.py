from data import *
from inference import infer
from evaluation import adjacency,coordinates,matching
import hashlib
def run():
    m=dict(np.load(R/'model_11.npz'));names=json.loads((R/'pred_11/methods.json').read_text())
    tau={r['method']:float(r['tau']) for r in csv.DictReader((R/'thresholds_11.csv').open())}
    rows=[];selected=[]
    for group in sorted({r['group'] for r in manifest if r['role']=='test'}):
        selected+=sorted([r for r in manifest if r['role']=='test' and r['group']==group],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:2]
    for row in selected:
        t=image(row,'template');real=image(row,'image');uid=row['id'];gt=boxes(row)
        ry,rx=np.where(t[32:-32,32:-32]<20);idx=int(uid)%len(rx)
        py,px=int(ry[idx])+32,int(rx[idx])+32
        tiny=t.copy();tiny[py:py+3,px:px+3]=quant(tiny[py:py+3,px:px+3].astype(float)+10)
        for kind in range(-1,15):
            def pert(im):
                if kind<0:return im,(0,0)
                return perturb(im,kind,np.random.default_rng(int(uid)+kind))
            normal,_=pert(t);syn,_=pert(tiny);true_mask=normal!=syn
            iy,ix=np.where(true_mask)
            for condition,im in [('normal',t),('real',real),('synthetic',tiny)]:
                y,move=pert(im);_,v=registration(t,y);q,g=v['subpixel']
                out,signed,_=infer(t,q,m,11,False,condition=='synthetic')
                shift=np.array([g['dx']+move[1],g['dy']+move[0]])
                for method in names:
                    s,o=out[method];pts=coordinates(o,shift);hits=matching(np.flatnonzero(s>tau[method]),adjacency(pts,gt)) if condition=='real' else set()
                    rec=dict(id=uid,kind=kind,condition=condition,method=method,alerts=int((s>tau[method]).sum()),hits=len(hits),gt=len(gt) if condition=='real' else 0,actual_mask_px='',local_peak_error='',global_peak_error='')
                    if condition=='synthetic' and method in signed:
                        a=abs(signed[method]);cy,cx=np.rint([iy.mean()-g['dy'],ix.mean()-g['dx']]).astype(int)
                        def err(lo,hi,le,ri):
                            yp,xp=np.unravel_index(a[lo:hi,le:ri].argmax(),a[lo:hi,le:ri].shape)
                            return float(np.hypot(iy-yp-lo-g['dy'],ix-xp-le-g['dx']).min())
                        rec.update(actual_mask_px=len(iy),local_peak_error=err(cy-12,cy+13,cx-12,cx+13),global_peak_error=err(12,len(a)-12,12,len(a)-12))
                    if condition=='synthetic' and method not in signed:
                        pos=coordinates(o,[g['dx'],g['dy']])
                        nearby=np.flatnonzero((abs(pos[:,0]-ix.mean())<=12)&(abs(pos[:,1]-iy.mean())<=12))
                        def peak_distance(index):
                            x,y=pos[index]
                            return float(np.hypot(ix-x,iy-y).min())
                        rec.update(actual_mask_px=len(iy),local_peak_error=peak_distance(nearby[s[nearby].argmax()]) if len(nearby) else np.nan,global_peak_error=peak_distance(s.argmax()))
                    rows.append(rec)
    save('stress_cases',rows);summary=[]
    for kind in range(-1,15):
        for method in names:
            get=lambda cond:[r for r in rows if (r['kind'],r['method'],r['condition'])==(kind,method,cond)]
            n=get('normal');real=get('real');syn=get('synthetic')
            summary.append(dict(kind=kind,method=method,images=len(n),normal_fp_image=np.mean([r['alerts'] for r in n]),normal_image_fpr=np.mean([r['alerts']>0 for r in n]),real_recall=sum(r['hits'] for r in real)/sum(r['gt'] for r in real),real_fp_image=np.mean([r['alerts']-r['hits'] for r in real]),local_peak_error_px=np.median([r['local_peak_error'] for r in syn]),global_peak_error_px=np.median([r['global_peak_error'] for r in syn])))
    save('stress',summary)
if __name__=='__main__':run()
