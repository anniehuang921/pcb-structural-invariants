from collections import deque
from run import *
from data import root
def main():
    grids=np.indices((56,56));xy=np.column_stack([13+11*grids[1].ravel(),13+11*grids[0].ravel()])
    archive=np.load(OUT/'scores.npz')
    rng=np.random.default_rng(31027);out=[];coverage=[]
    for r in manifest:
        if r['role']!='test':continue
        t=(image(r,'template')>=128).astype('uint8')*255;v=tiles(t);stored=archive[r['id']]
        row=next(i for i in csv.DictReader((OUT/'registration.csv').open()) if i['id']==r['id'])
        edges=adjacency(xy+[float(row['dx']),float(row['dy'])],boxes(r))
        valid=stored[-1]>0;diff=stored[0]>stored[3]
        inside=np.zeros(len(valid),bool);inside[list(edges)]=True
        coverage.append(dict(id=r['id'],tiles=len(v),eligible=int(valid.sum()),changed=int(diff.sum()),inside=int(inside.sum()),inside_eligible=int((inside&valid).sum()),inside_changed=int((inside&diff).sum())))
        for idx in rng.permutation(np.flatnonzero(valid))[:8]:
            x=v[idx];f=x>0
            sy,sx=[(0,1),(1,0)][rng.integers(2)]
            y0,x0=8+(idx//56)*11,8+(idx%56)*11
            normal=t[y0+sy:y0+sy+11,x0+sx:x0+sx+11];k=int((normal!=x).sum())
            if not 1<=k<=25:continue
            edge=f & ((np.roll(f,1,0)!=f)|(np.roll(f,-1,0)!=f)|(np.roll(f,1,1)!=f)|(np.roll(f,-1,1)!=f))
            seeds=np.argwhere(edge)
            if len(seeds)==0:continue
            seed=tuple(seeds[rng.integers(len(seeds))]);queue=deque([seed]);seen={seed};pts=[]
            while queue and len(pts)<k:
                py,px=queue.popleft();pts.append((py,px))
                for a,b in ((py+1,px),(py-1,px),(py,px+1),(py,px-1)):
                    if 0<=a<11 and 0<=b<11 and f[a,b] and (a,b) not in seen:
                        queue.append((a,b));seen.add((a,b))
            if len(pts)<k:continue
            notch=x.copy()
            for yy,xx in pts:notch[yy,xx]=0
            a,_=score(np.array([x,x]),np.array([normal,notch]))
            assert a[0,0]==a[0,1]
            for j,n in enumerate(NAMES):
                out.append(dict(id=r['id'],tile=idx,k=k,method=n,shift_score=a[j,0],notch_score=a[j,1],win=int(a[j,1]>a[j,0]),tie=int(a[j,1]==a[j,0])))
    save('template_injections',out);save('coverage',coverage)
if __name__=='__main__':main()
