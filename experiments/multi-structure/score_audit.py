"""Weakly labeled score distributions and the best tile center per annotated box."""
import numpy as np
from run import OUT,PARENT,read,save,pcb,centers
def main():
    regs={(r['id'],r['policy']):r for r in read(PARENT/'results/registration.csv')}
    archive=np.load(OUT/'tile_scores_11.npz');pool={};box_scores=[]
    for r in read(PARENT/'results/manifest.csv'):
        ident=r['id'];role=r['role']
        if role=='fit':continue
        v=archive[ident+'_subpixel'];g=regs[ident,'subpixel'];t=pcb.read(r['template'])
        xy=centers(t,11)+[float(g['dx']),float(g['dy'])];weak=np.zeros(len(v),bool)
        if role=='test':
            for j,(a,b,c,d,cl) in enumerate(np.loadtxt(pcb.ROOT/'PCBData'/r['annotation'],dtype=int,ndmin=2)):
                sel=(a<=xy[:,0])&(xy[:,0]<c)&(b<=xy[:,1])&(xy[:,1]<d);weak|=sel
                mx=np.max(v[sel,:3],0) if sel.any() else ['']*3
                box_scores.append(dict(id=ident,box=j,class_id=cl,centers=int(sel.sum()),H1=mx[0],H2=mx[1],H3=mx[2],width_eligible=int(v[sel,4].sum())))
        for part,sel in [('all',np.ones(len(v),bool)),('inside',weak),('outside',~weak)]:
            if sel.any():pool.setdefault((role,part),[]).append(v[sel])
    rows=[]
    for (role,part),arrays in pool.items():
        v=np.concatenate(arrays)
        for k,h in enumerate(['H1','H2','H3','RMS']):
            q=np.quantile(v[:,k],[.5,.9,.99,1]);rows.append(dict(role=role,part=part,H=h,n=len(v),
                eligible_width=int(v[:,4].sum()),mean=v[:,k].mean(),median=q[0],p90=q[1],p99=q[2],maximum=q[3]))
    save('score_pooled',rows);save('box_max_scores',box_scores)
if __name__=='__main__':main()
