"""CPU only; invoke with DEEPPCB pointing to the official checkout."""
import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'saab_tiny_defect'))
from data import image,manifest,boxes,registration,warp
from evaluation import adjacency,matching,add
U=np.load(HERE.parent/'saab_tiny_defect/results/model_11.npz')['U']
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
NAMES=['RMS','Saab','whole','H']
def save(n,rows):
    with (OUT/(n+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def score(t,y,saab=True):
    d=y.astype(float)-t
    rms=np.sqrt(np.mean(d*d,(1,2)))
    z=np.sqrt(np.mean((d.reshape(-1,121)@U.T)**2,1)) if saab else rms
    if saab:np.testing.assert_allclose(z,rms,atol=1e-9)
    x=t>=128;s=(y>=128).astype('int8')-x
    def measure(x,s):
        transitions=(x[:,:,1:]!=x[:,:,:-1]).sum(2)
        width=x.sum(2)
        eligible=(~x[:,:,0])&(~x[:,:,-1])&(transitions==2)&(width>=2)&(width<=7)
        mass=(abs(s).sum(2)*eligible).sum(1)
        imbalance=(abs(s.sum(2))*eligible).sum(1)
        ratio=np.divide(imbalance,mass,out=np.ones(len(x)),where=mass>0)
        return eligible.sum(1),ratio
    n,a=measure(x,s);m,b=measure(x.transpose(0,2,1),s.transpose(0,2,1))
    valid=np.maximum(n,m)>=3
    h=np.where(valid,np.where(n>=m,a,b),1)
    mass=abs(s).sum((1,2));whole=np.divide(abs(s.sum((1,2))),mass,out=np.ones(len(x)),where=mass>0)
    return np.stack([rms,z,rms*whole,rms*h]).round(8),valid
def tiles(a):return a[8:624,8:624].reshape(56,11,56,11).transpose(0,2,1,3).reshape(-1,11,11)
def synthetic():
    out=[];examples=[]
    for width in (4,5,6):
        for disp in (-2,-1,1,2):
            for angle in ('vertical','horizontal'):
                for low,hi in ((0,255),(70,180),(110,145)):
                    x=np.zeros((11,11),bool);l=(11-width)//2;x[:,l:l+width]=True
                    shifted=np.roll(x,disp,axis=1);budget=int(np.count_nonzero(x!=shifted))
                    pts=[(i,j) for i in sorted(range(11),key=lambda i:abs(i-5)) for j in range(l,l+width)]
                    notch=x.copy()
                    for i,j in pts[:budget]:notch[i,j]=False
                    bilateral=x.copy()
                    minus=[(i,j) for i in range(5) for j in range(l,l+width)]
                    plus=[(i,j) for i in range(5,11) for j in sorted(np.where(~x[i])[0],key=lambda j:min(abs(j-l),abs(j-l-width+1)))]
                    if len(minus)<budget//2:continue
                    for i,j in minus[:budget//2]:bilateral[i,j]=False
                    for i,j in plus[:budget//2]:bilateral[i,j]=True
                    combo=np.roll(notch,disp,axis=1)
                    # Width-preserving local jog: local deformation, zero net change per row.
                    jog=x.copy();jog[3:8]=np.roll(jog[3:8],disp,axis=1)
                    labels=['shift','notch','balanced','shift_notch','jog']
                    masks=[x,shifted,notch,bilateral,combo,jog]
                    arr=np.array([np.where(v if angle=='vertical' else v.T,hi,low) for v in masks])
                    values,ok=score(np.repeat(arr[:1],5,0),arr[1:])
                    assert np.all(values[0,:3]==values[0,0]) and np.all(ok)
                    if len(examples)==0:examples=arr
                    for a,name in enumerate(labels):
                        for k,n in enumerate(NAMES):
                            out.append(dict(width=width,disp=disp,angle=angle,contrast=hi-low,case=name,method=n,changed=int((arr[a+1]!=arr[0]).sum()),score=values[k,a],shift_score=values[k,0],paired_win=float(values[k,a]>values[k,0])+.5*float(values[k,a]==values[k,0])))
    save('mechanism',out);np.save(OUT/'example.npy',examples)
def build():
    rows=[];grid=np.indices((56,56));xy=np.column_stack([13+11*grid[1].ravel(),13+11*grid[0].ravel()])
    for r in manifest:
        if r['role']=='fit':continue
        t,y=image(r,'template'),image(r,'image')
        _,v=registration(t,y);q,g=v['subpixel']
        s,ok=score(tiles(t),tiles(q));p=xy+[g['dx'],g['dy']];b=boxes(r)
        rows.append((r,s,adjacency(p,b),b))
        yield r,s,ok,p,b,g
def operating(ss,edges,budget):
    a=np.array(ss);flat=a.ravel();order=np.argsort(-flat,kind='stable');end=hits=0;owners=[{} for i in edges];best=(0,0,np.inf)
    while end<len(flat) and flat[order[end]]>0:
        v=flat[order[end]]
        while end<len(flat) and flat[order[end]]==v:
            f,j=divmod(int(order[end]),a.shape[1]);end+=1
            hits+=int(add(j,edges[f],owners[f],set()))
        if end-hits>budget:break
        if hits>best[0]:best=(hits,end,v)
    return best
def real():
    ds={'validation':[],'test':[]};register=[];raw={}
    for r,s,ok,p,b,g in build():
        ds[r['role']].append((r,s,adjacency(p,b),b))
        raw[r['id']]=np.vstack([s,ok]);register.append(dict(id=r['id'],group=r['group'],valid=ok.sum(),**g))
    np.savez_compressed(OUT/'scores.npz',**raw);save('registration',register)
    metrics=[];cases=[];thresholds={}
    for k,n in enumerate(NAMES):
        val,test=ds['validation'],ds['test']
        thresholds[n]=operating([v[1][k] for v in val],[v[2] for v in val],20)[2]
        diag=operating([v[1][k] for v in test],[v[2] for v in test],37)[2]
        for op,tau,data in [('val',thresholds[n],val),('locked',thresholds[n],test),('common',thresholds['RMS'],test),('froc',diag,test)]:
            h=a=ng=0
            for r,s,edges,b in data:
                idx=np.flatnonzero(s[k]>=tau);hit=matching(idx,edges);h+=len(hit);a+=len(idx);ng+=len(b)
                cases.append(dict(method=n,op=op,id=r['id'],group=r['group'],alerts=len(idx),hits=len(hit),gt=len(b),hit_indices=' '.join(map(str,sorted(hit))),classes=' '.join(map(str,b[:,-1]))))
            metrics.append(dict(method=n,op=op,tau=tau,hits=h,gt=ng,alerts=a,fp=a-h,fp_image=(a-h)/len(data),precision=h/a if a else '',recall=h/ng))
    save('metrics',metrics);save('cases',cases)
    summary=[]
    for n in NAMES:
        rows=[r for r in cases if r['method']==n and r['op']=='locked']
        for cl in range(1,7):
            h=g=0
            for r in rows:
                cs=list(map(int,r['classes'].split()));g+=cs.count(cl);h+=sum(cs[j]==cl for j in map(int,r['hit_indices'].split()))
            summary.append(dict(method=n,subset='class'+str(cl),hits=h,gt=g))
        for gr in sorted({r['group'] for r in rows}):
            subset=[r for r in rows if r['group']==gr];summary.append(dict(method=n,subset=gr,hits=sum(r['hits'] for r in subset),gt=sum(r['gt'] for r in subset)))
    save('subgroups',summary)
    return thresholds
def stress(thresholds):
    rows=[]
    for r in manifest:
        if r['role']!='test':continue
        t=image(r,'template');x=tiles(t)
        for dy,dx in ((0,1),(1,0),(1,1),(1,-1),(0,-1),(-1,0),(-1,-1),(-1,1)):
            for mag in (1,2):
                y=warp(t,dy*mag,dx*mag).astype('uint8')
                _,v=registration(t,y);q,g=v['subpixel']
                for policy,img in [('raw',y),('registered',q)]:
                    s,_=score(x,tiles(img),False)
                    for k,n in enumerate(NAMES):
                        rows.append(dict(id=r['id'],dy=dy*mag,dx=dx*mag,policy=policy,method=n,alerts=int((s[k]>=thresholds[n]).sum()),common_alerts=int((s[k]>=thresholds['RMS']).sum()),applied=g['accepted']))
    save('normal_stress',rows)
if __name__=='__main__':synthetic();tau=real();stress(tau)
