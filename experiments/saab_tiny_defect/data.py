import csv, hashlib, json, os, sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
R=D/'results';V=D/'visualizations'
cfg=json.loads((D/'config.json').read_text())
root=Path(os.environ.get('DEEPPCB','/tmp/pcb-syndrome-official'))
manifest=json.loads((D.parent/'deeppcb-recheck/source_bundle/prior/sample.json').read_text())
sys.path.insert(0,str(D.parent/'finite-field'))
from registration import warp,registration
def save(name,rows):
    if not rows:return
    with (R/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def image(r,key):return np.asarray(Image.open(root/r[key]).convert('L'))
def boxes(r):return np.loadtxt(root/r['annotation'],dtype=int,ndmin=2)
def quant(a):return np.clip(np.rint(a),0,255).astype('uint8')
def audit():
    hashes={};thumb=[];audit=[]
    for r in manifest:
        a=image(r,'template');h=hashlib.sha256(a.tobytes()).hexdigest()
        assert h not in hashes or hashes[h]==r['role'];hashes[h]=r['role']
        b=np.array(Image.fromarray(a).resize((32,32),Image.Resampling.BOX),float)
        thumb.append(b);audit.append(dict(**r,sha256=h))
    for i,(r,b) in enumerate(zip(audit,thumb)):
        dist,j=min((abs(b-x).mean(),j) for j,x in enumerate(thumb) if audit[j]['role']!=r['role'])
        r.update(nearest_other=audit[j]['id'],thumbnail_mae=dist)
    assert len({r['id'] for r in audit})==184
    assert len({(r['group'],r['role']) for r in audit})==len({r['group'] for r in audit})==11
    save('split_audit',audit)
def perturb(a,kind,rng):
    if kind<12:
        dy,dx=[(0,1),(1,0),(1,1)][kind//4];mag=[.25,.5,1,2][kind%4]*rng.choice([-1,1])
        return quant(warp(a,dy*mag,dx*mag)),(dy*mag,dx*mag)
    if kind==12:return quant(a.astype(float)+rng.choice([-8,8])),(0,0)
    if kind==13:return quant(a*rng.choice([.9,1.1])),(0,0)
    return quant(a+rng.normal(0,2,a.shape)),(0,0)
def generate(role,count,seed):
    rng=np.random.default_rng(seed)
    xx,yy=np.meshgrid(np.arange(17)-8,np.arange(17)-8)
    clean=[];normal=[];alone=[];both=[];meta=[]
    for row in [r for r in manifest if r['role']==role]:
        a=image(row,'template')
        gy,gx=np.gradient(a.astype(float));edge=np.maximum(abs(gx),abs(gy))>40
        edge|=(np.roll(edge,1,0)|np.roll(edge,-1,0)|np.roll(edge,1,1)|np.roll(edge,-1,1))
        regions=[edge,(~edge)&(a>=128),(~edge)&(a<128)]
        for region in regions:region[:14]=region[-14:]=False;region[:,:14]=region[:,-14:]=False
        positions=[np.argwhere(m) for m in regions]
        for i in range(count):
            loc=i%3
            if not len(positions[loc]):loc=0
            py,px=positions[loc][rng.integers(len(positions[loc]))]
            hold=role=='test' and i%2==1
            offsets=[-3,3] if hold else [-2,-1,0,1,2]
            oy,ox=rng.choice(offsets,2);cy,cx=py-oy,px-ox
            patch=a[cy-8:cy+9,cx-8:cx+9]
            kind=int(rng.integers(15))
            n,_=perturb(patch,kind,rng)
            shape=rng.choice(['point','square3','square5','square7','break','bump','notch','hole','bridge']+(['cross','diamond'] if hold else []))
            amp=int(rng.choice(cfg['unseen_amplitudes'] if hold else cfg['train_amplitudes']))
            sign=int(rng.choice([-1,1]));u=xx-ox;v=yy-oy
            if rng.random()<.5:u,v=v,u
            bright=patch>=128
            if shape=='point':mask=(u==0)&(v==0)
            elif shape.startswith('square'):mask=np.maximum(abs(u),abs(v))<=int(shape[-1])//2
            elif shape=='hole':mask=(u*u+v*v<=2)&bright;sign=-1
            elif shape=='cross':mask=((u==0)|(v==0))&(abs(u)+abs(v)<=3)
            elif shape=='diamond':mask=abs(u)+abs(v)<=3
            elif shape=='break':mask=(abs(u)<=1)&(abs(v)<=3)&bright;sign=-1
            elif shape=='notch':mask=(abs(u)+abs(v)<=2)&bright&edge[cy-8:cy+9,cx-8:cx+9];sign=-1
            elif shape=='bump':mask=(abs(u)+abs(v)<=2)&~bright&edge[cy-8:cy+9,cx-8:cx+9];sign=1
            else:
                mask=np.zeros_like(bright);sign=1
                for plane in (bright,bright.T):
                    rowi=8+(oy if plane is bright else ox);coli=8+(ox if plane is bright else oy)
                    idx=np.flatnonzero(plane[rowi])
                    left=idx[idx<coli];right=idx[idx>coli]
                    if not plane[rowi,coli] and len(left) and len(right) and right[0]-left[-1]<=8:
                        dest=mask if plane is bright else mask.T
                        dest[rowi,left[-1]+1:right[0]]=True;break
            delta=sign*amp*mask
            e=quant(patch.astype(int)+delta);y=quant(n.astype(int)+delta)
            clean.append(patch);normal.append(n);alone.append(e);both.append(y)
            meta.append(dict(id=row['id'],py=int(py),px=int(px),oy=int(oy),ox=int(ox),location=['edge','line','background'][loc],shape=shape,amp=amp,sign=sign,nuisance=kind,challenge=int(hold),changed=int(np.count_nonzero(y!=n))))
    arr=np.array([clean,normal,alone,both]);save('synthetic_'+role,meta)
    np.savez_compressed(R/('synthetic_'+role+'.npz'),images=arr,mask_e=arr[2]!=arr[0],mask_joint=arr[3]!=arr[1])
    return arr,meta
