"""Post-hoc breakdown; label access is restricted to scoring already-defined models."""
import csv,json
import numpy as np
import pcb
from field import checks,key,make_index,tolerance,feasible
from synthetic import emit

def main():
    rows=list(csv.DictReader((pcb.OUT/'manifest.csv').open()))
    data=[];states=[]
    for r in rows:
        if r['role'] not in ('fit','test'):continue
        t,y=pcb.inputs(r);_,geom=pcb.registration(t,y);q,g=geom['subpixel']
        sig=checks(pcb.tiles(q.astype(int)-t,11),finite=False)
        if r['role']=='fit':states.append(sig)
        else:data.append((r,t,sig,g))
    bank=tolerance(np.concatenate(states),8)
    index=make_index(11,'both',True,bank,pcb.AMPS,True)
    stats=[];sizes=[]
    for r,t,sig,g in data:
        boxes=np.loadtxt(pcb.ROOT/'PCBData'/r['annotation'],dtype=int,ndmin=2)
        for a,b,c,d,cl in boxes:
            sizes.append(dict(id=r['id'],width=c-a,height=d-b,area=(c-a)*(d-b),class_id=cl))
        count=np.zeros((2,4),int)
        for k,(v,patch) in enumerate(zip(sig%257,pcb.tiles(t,11))):
            row,col=divmod(k,(t.shape[1]-16)//11)
            x=8+col*11+g['dx'];y=8+row*11+g['dy']
            inside=int(any(x<c and x+11>a and y<d and y+11>b for a,b,c,d,_ in boxes))
            opts=index.get(key(v),[])
            case=0 if not opts else 1 if ((),0) in opts else 2 if not feasible(opts,patch.ravel()) else 3
            count[inside,case]+=1
        for i,c in enumerate(count):
            stats.append(dict(id=r['id'],overlaps_box=i,empty=int(c[0]),null_allowed=int(c[1]),
                physically_rejected=int(c[2]),candidate=int(c[3])))
    emit('dictionary_audit.csv',stats);emit('box_sizes.csv',sizes)
    # Retain per-image P90 and 1..5 px empirical coverage; images with no eligible landmark are explicit.
    audit=list(csv.DictReader((pcb.OUT/'landmark_audit.csv').open()));quality=[]
    for r,*_ in data:
        for policy in pcb.POL:
            a=[float(v['after']) for v in audit if v['id']==r['id'] and v['policy']==policy and v['outside_gt']=='1']
            quality.append(dict(id=r['id'],policy=policy,landmarks=len(a),p90=np.quantile(a,.9) if a else '',
                **{f'within_{k}px':np.mean(np.array(a)<=k) if a else '' for k in range(1,6)}))
    emit('registration_quality.csv',quality)
if __name__=='__main__':main()
