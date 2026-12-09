from pathlib import Path
import os,sys,csv,json,time,hashlib
from collections import Counter
import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view as windows
D=Path(__file__).resolve().parent;E=D.parent/'experiments';R=D/'results';M=D/'models';M.mkdir(exist_ok=True)
root=Path(os.getenv('DEEPPCB','/tmp/pcb-syndrome-official'))/'PCBData'
sys.path[:0]=[str(E/'adaptive_saab'),str(E/'saab_tiny_defect'),str(E/'saab-geometry'),str(E/'finite-field')]
from registration import registration
from model import basis
from evaluation import adjacency,matching,add
from synth_eval import rankmetrics
from restoration import ridge
from data import perturb
seed=20261210;S=(7,11,13)
def write(path,rows):
    if rows:
        with path.open('w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def read(path):return list(csv.DictReader(path.open()))
def im(r,k):return np.asarray(Image.open(root/r[k]).convert('L'))
def gt(r):return np.loadtxt(root/r['annotation'],int,ndmin=2)
def pair(r):
    t=im(r,'template');a,v=registration(t,im(r,'query'));y,g=v['subpixel']
    return t,y,np.array([g['dx'],g['dy']]),a,g
def centers(t,y):
    phase=(t>=128)!=(y>=128)
    avg=windows(phase,(3,3)).sum((-1,-2))
    grid=avg[11:627,11:627].reshape(56,11,56,11).transpose(0,2,1,3).reshape(-1,121)
    yy,xx=np.divmod(np.arange(121),11);off=(grid*200-(yy-5)**2-(xx-5)**2).argmax(1)
    row,col=np.divmod(np.arange(len(off)),56)
    return np.c_[12+11*col+off%11,12+11*row+off//11],grid.max(1)
def patches(im,p,w):
    h=w//2;return windows(im,(w,w))[p[:,1]-h,p[:,0]-h].reshape(len(p),-1)
def split():
    old=json.loads((E/'deeppcb-first/sample.json').read_text());more=json.loads((E/'deeppcb-recheck/source_bundle/prior/sample.json').read_text())
    prior={r['id'] for r in old+more}
    for f in [E/'saab-geometry/results/manifest.csv',E/'finite-field/results/manifest.csv']:prior.update(r['id'] for r in read(f))
    role={r['group']:r['role'] for r in more};rows=[];thumb=[];files=[]
    for orig in ['trainval','test']:
        for line in (root/(orig+'.txt')).read_text().splitlines():
            path,ann=line.split();p=Path(path);i=p.stem;g=p.parts[0];sp=role[g]
            r=dict(id=i,group=g,official=orig,role='excluded_prior' if sp=='test' and i in prior else sp,prior=int(i in prior),template=str(p.with_name(i+'_temp.jpg')),query=str(p.with_name(i+'_test.jpg')),annotation=ann)
            ims=[]
            for k in ['template','query']:
                a=im(r,k);assert a.shape==(640,640);r[k+'_hash']=hashlib.sha256(a.tobytes()).hexdigest();ims.append(np.array(Image.fromarray(a).resize((32,32),Image.Resampling.BOX)))
            b=gt(r);assert (b[:,:2]>=0).all() and (b[:,2:4]<=640).all() and (b[:,2:4]>b[:,:2]).all() and np.isin(b[:,4],np.arange(1,7)).all()
            for c in range(1,7):r['class'+str(c)]=sum(b[:,4]==c)
            rows.append(r);thumb.append(ims)
    assert len(rows)==len({r['id'] for r in rows})==1500
    # Prefer reserving the higher-priority split when two very similar images cross splits.
    arr=np.array(thumb,dtype=np.int16);rank={'fit':0,'validation':1,'test':2,'excluded_prior':-1,'excluded_duplicate':-1}
    for i,r in enumerate(rows):
        if rank[r['role']]<0:continue
        ix=[j for j,s in enumerate(rows) if rank.get(s['role'],-1)>rank[r['role']]]
        if not ix:continue
        for j in range(0,len(ix),80):
            b=arr[ix[j:j+80]]
            if any((abs(b-arr[i,k]).mean((-1,-2))<=2).any() for k in (0,1)):
                r['role']='excluded_duplicate';break
    write(D/'split_manifest.csv',rows);print(Counter(r['role'] for r in rows))
if __name__=='__main__':split()
