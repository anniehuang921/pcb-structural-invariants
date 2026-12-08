"""Exploratory paired triggers on unchanged 95th-percentile thresholds."""
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from evaluate import read, write, assign, centers

def main(root):
    limits=[r for r in read('thresholds.csv') if r['setting']=='5%']
    tau=np.array([float(r['tau']) for r in limits]); records=[]; classes=defaultdict(Counter)
    counts=defaultdict(Counter)
    reg={r['id']:r for r in read('../finite-field/results/registration.csv') if r['policy']=='subpixel'}
    with np.load('../six-checks/results/primary_scores.npz') as scores:
        for r in read('../finite-field/results/manifest.csv'):
            if r['role']!='test':continue
            uid=r['id']; a=scores[uid].astype(float)>tau
            xy=centers(np.empty((640,640)),11)+[float(reg[uid]['dx']),float(reg[uid]['dy'])]
            boxes=np.loadtxt(root/'PCBData'/r['annotation'],ndmin=2,dtype=int)
            inside=np.zeros(len(xy),bool)
            for x,y,u,v,_ in boxes:
                inside|=(x<=xy[:,0])&(xy[:,0]<u)&(y<=xy[:,1])&(xy[:,1]<v)
            selectors={'any_two':a.sum(1)>=2, **{f'H{i+1}':a[:,i] for i in range(6)},
                       **{f'H{i+1}+H{j+1}':a[:,i]&a[:,j] for i,j in combinations(range(6),2)}}
            for name,sel in selectors.items():
                inner=int(np.count_nonzero(sel&inside));owner=assign(xy[sel&inside],boxes)
                c=Counter(alerts=int(sel.sum()),hit=len(owner),outside=int(np.count_nonzero(sel&~inside)),
                          duplicate=inner-len(owner),gt=len(boxes))
                assert c['alerts']==c['outside']+c['duplicate']+c['hit']
                counts[name].update(c);records.append(dict(id=uid,method=name,**c))
                for j,b in enumerate(boxes):
                    by=classes[name,int(b[-1])];by['gt']+=1;by['hits']+=int(j in owner)
    summary=[dict(method=name,**c,precision=c['hit']/c['alerts'] if c['alerts'] else '',recall=c['hit']/c['gt'],
                  fp_image=(c['outside']+c['duplicate'])/24) for name,c in counts.items()]
    write('pair_summary',summary);write('pair_images',records)
    write('pair_class',[dict(method=n,class_id=k,**c) for (n,k),c in classes.items()])
    baseline=counts['any_two'];assert (baseline['hit'],baseline['alerts'])==(164,17869)
if __name__=='__main__':main(Path(sys.argv[1]))
