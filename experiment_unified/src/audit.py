"""Read-only data audit. No training, method maps or performance evaluation."""
import csv,sys,subprocess,zipfile,platform,os
from collections import Counter,defaultdict
import PIL
from preprocess import *
from evaluate import edges,match
from numpy.lib.stride_tricks import sliding_window_view as windows
if not __debug__: raise RuntimeError('assertions required')
def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def save(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def main(base):
    root=base/'PCBData'
    git=lambda *args:subprocess.check_output(['git','--no-optional-locks','-C',base,*args]).decode().strip()
    assert git('rev-parse','HEAD')==cfg['dataset'] and not git('status','--porcelain')
    m=Path('protocol/manifest.csv')
    assert sha(m.read_bytes())==cfg['manifest']
    rows=list(csv.DictReader(m.open()))
    assert len(rows)==len({r['id'] for r in rows})==1500
    official={}
    for split in ['trainval','test']:
        for line in (root/(split+'.txt')).read_text().splitlines():
            p,b=line.split(); i=Path(p).stem
            assert i not in official
            official[i]=(split,p[:-4]+'_temp.jpg',p[:-4]+'_test.jpg',b)
    assert len(official)==1500
    gt=zipfile.ZipFile(base/'evaluation/gt.zip')
    ref={'np':np,'windows':windows}
    code=Path('protocol/reference/centers.py').read_bytes()
    exec(code,ref)
    stats=defaultdict(Counter); groups=defaultdict(set); thumbs=[]; hashes=defaultdict(set)
    ids=[]; records=[]; modes=Counter(); area=[]; blank=[]; files=set()
    cal=set(sorted((r['id'] for r in rows if r['role']=='fit'),key=lambda i:sha(i.encode()))[::5])
    fit=[]; calibration=[]; points=[];ctrl=fixed()
    np.save('protocol/fixed.npy',ctrl)
    for r in rows:
        i,g,role=r['id'],r['group'],r['role']
        assert official[i]==tuple(r[k] for k in ['official','template','query','annotation'])
        assert all(r[k].split('/')[0]==g for k in ('template','query','annotation'))
        if role=='test': assert r['prior']=='0'
        groups[role].add(g); s=stats[role];s['images']+=1;s[r['official']]+=1
        a=dict(id=i,group=g,role=role); imgs=[]
        for key in ('template','query'):
            path=root/r[key]; files.add(r[key]); u,mode=decode(path);imgs.append(u);modes[mode]+=1
            h=sha(u.tobytes()); assert h==r[key+'_hash'],(i,key,h)
            a[key+'_raw']=sha(path.read_bytes());a[key+'_decoded']=h;a[key+'_mode']=mode
            if key=='template' and u.min()==255: blank.append(i)
            if role in ('fit','test','validation'):
                hashes[h].add(role);ids.append((i,key,role))
                thumbs.append(np.array(Image.fromarray(u).resize((32,32),Image.Resampling.BOX)).ravel())
        if role=='fit':
            (calibration if i in cal else fit).append(dict(id=i,group=g,template=r['template'],raw_sha=a['template_raw']))
        x,y,mask,p0hash=p0(*imgs);assert mask.all() and x.dtype==y.dtype==np.float32
        p=centers(x,y)
        assert np.array_equal(p,ref['centers'](*imgs)[0])
        assert np.array_equal(p,((p-12)%11)+ctrl-5) and len(np.unique(p,axis=0))==3136
        points.append(p);a["legacy_candidate_sha"]=sha(p.tobytes());a["candidate_sha"]=sha(ctrl.tobytes());a['offcenter']=int((p!=ctrl).any(1).sum());s['offcenter']+=a['offcenter']
        label=(root/r['annotation']).read_bytes();a['annotation_sha']=sha(label)
        if r['official']=='test':assert gt.read(i+'.txt').split()==label.split()
        b=np.array([list(map(int,l.split())) for l in label.splitlines() if l.strip()])
        assert b.shape[1]==5 and (b[:,:2]>=0).all() and (b[:,2:4]<=640).all() and (b[:,2:4]>b[:,:2]).all()
        assert np.isin(b[:,4],range(1,7)).all()
        for j in range(1,7):
            k='class'+str(j);assert (b[:,4]==j).sum()==int(r[k]);s[k]+=int(r[k])
        z=(b[:,2]-b[:,0])*(b[:,3]-b[:,1]);area.extend(z.tolist())
        for n,count in enumerate(np.bincount(np.searchsorted([256,1024,4096],z),minlength=4)):s['bin'+str(n)]+=int(count)
        a['boxes']=len(b);s['boxes']+=len(b)
        for name,c in [('legacyP0',p),('grid',ctrl)]:
            e=edges(c,b);a[name]=len(match(sorted(e),e));s[name]+=a[name]
        records.append(a)
    roles=['fit','validation','test']
    assert all(groups[k].isdisjoint(groups[j]) for k in roles for j in roles if k!=j)
    assert all(len(v)==1 for v in hashes.values())
    assert [(stats[k]['images'],stats[k]['boxes']) for k in roles]==[(938,6697),(227,1218),(234,1467)]
    assert len(list(root.glob('group*/*/*.txt')))==1500
    extra=sorted({str(p.relative_to(root)) for p in root.rglob('*.jpg')}-files)
    assert extra==['group90100/90100/90100034_temp.jpg']
    # Exact L1 on all cross-role pairs, including template/query crossings.
    arr=np.array(thumbs,np.int16);near={}
    for j,k in enumerate(roles):
        for l in roles[:j]:
            ix=[t for t,v in enumerate(ids) if v[2]==k];iy=[t for t,v in enumerate(ids) if v[2]==l]
            B=arr[iy];best=1e6;hits=0
            for t in ix:
                d=np.abs(B-arr[t]).mean(1);hits+=int((d<=2).sum())
                if d.min()<best: best=float(d.min());who=(ids[t],ids[iy[d.argmin()]])
            near[k+'-'+l]=[best,who,hits]
    np.save('audit/C.npy',np.stack(points))
    write('audit_manifest.csv',records)
    write('protocol/fit_only.csv',fit);write('protocol/cal_only.csv',calibration)
    for name in ("fit","cal"):
        allow=whitelist(name)
        for item in allow.values(): template(root,item,allow)
    save('split_manifest.json',{k:[r['id'] for r in rows if r['role']==k] for k in sorted(groups)})
    z=dict(config_sha=sha(Path('protocol/config.yaml').read_bytes()),P0=p0hash,mode=modes,roles=stats,
           groups={k:sorted(v) for k,v in groups.items()},blank=blank,extra=extra,area=[min(area),max(area)],
           near=near,fit=len(fit),cal=len(calibration),legacy_candidate_sha=sha(np.stack(points).tobytes()),
           candidate_sha=sha(ctrl.tobytes()),reference_sha=sha(code),manifest=cfg['manifest'],dataset=cfg['dataset'])
    save('audit/summary.json',z);print(json.dumps(z))
    save('audit/environment.json',dict(cpu=platform.processor(),machine=platform.machine(),os=platform.platform(),
         python=sys.version,numpy=np.__version__,pillow=PIL.__version__,threads={k:v for k,v in os.environ.items() if k in
         ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']}))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
