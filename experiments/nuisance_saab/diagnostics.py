from run import *
from synth_eval import rankmetrics
from PIL import Image,ImageDraw
import zipfile,platform,subprocess
from collections import Counter
def load():
    models={}
    for w in S:
        m=np.load(R/f'model_{w}.npz');models[w]={k[:-1]:(m[k],m[k[:-1]+'1']) for k in m if k.endswith('0')}
    return models,{(int(r['w']),r['name']):float(r['factor']) for r in read(R/'normalization.csv')}
def synthetic(ms,cal):
    stats=[];samples=[];dist=[];th={};pth={}
    for role in ['validation','fit','test']:
        arr=np.load(OLD/f'results/synthetic_{role}.npz');mask=arr['mask_joint'][:,5:12,5:12]
        meta=read(OLD/f'results/synthetic_{role}.csv');area=mask.sum((1,2));ok=area>0
        maps=[]
        for im in arr['images'][[1,3]]:
            accum={}
            for w in S:
                q=crop(im,w)
                for n,(A,c) in ms[w].items():
                    v=abs(q@A+c).reshape(-1,w,w);i=(w-7)//2;v=v[:,i:i+7,i:i+7]
                    if w==11 and n in ('B0','B1'):accum[n]=v.copy()
                    if n=='B0':continue
                    key='B2' if n=='B1' else n
                    accum[key]=accum.get(key,0)+v/cal[w,n]/3
            maps.append(accum)
        for n,a in maps[0].items():
            b=maps[1][n];u=a.max((1,2));v=b.max((1,2))
            if role=='validation':th[n]=np.quantile(u,.99,method='higher');pth[n]=np.quantile(a,.99,method='higher')
            pred=b>pth[n];iou=(pred&mask).sum((1,2))/np.maximum(1,(pred|mask).sum((1,2)))
            for i,m in enumerate(meta):
                samples.append(dict(role=role,id=m['id'],patch=i,method=n,changed_in_7=area[i],normal=u[i],joint=v[i],iou=iou[i],shape=m['shape'],nuisance=m['nuisance']))
            for k,ix in [('all',ok),('one_pixel',area==1),('2_to_9',(area>1)&(area<=9)),('10_plus',area>=10)]:
                auc,ap=rankmetrics(v[ix],u[ix]);stats.append(dict(role=role,method=n,subset=k,n=sum(ix),auc=auc,ap=ap,recall_at_val_1pct=np.mean(v[ix]>th[n]),observed_fpr=np.mean(u[ix]>th[n]),iou=iou[ix].mean()))
            for k,vals in [('normal',u),('joint_changed',v[ok])]:
                dist.append(dict(role=role,method=n,kind=k,q50=np.median(vals),q90=np.quantile(vals,.9),q99=np.quantile(vals,.99)))
    save('synthetic',stats);save('synthetic_cases',samples);save('distributions',dist)
def audit():
    from data import root
    from pypdf import PdfReader
    repo=HERE.parents[1];groups={};sha={};ids=set();rows=[];near=[]
    for r in manifest:
        assert r['id'] not in ids;ids.add(r['id']);assert groups.setdefault(r['group'],r['role'])==r['role']
        for key in (['template'] if r['role']=='fit' else ['template','image']):
            im=image(r,key);h=hashlib.sha256(im.tobytes()).hexdigest()
            assert sha.setdefault(h,r['role'])==r['role']
            near.append((r,np.array(Image.fromarray(im).resize((32,32),Image.Resampling.BOX),float)))
            rows.append(dict(id=r['id'],group=r['group'],role=r['role'],source=r[key],sha256=h))
    save('manifest_audit',rows)
    near_rows=[]
    for r,im in near:
        v,j=min((abs(im-o).mean(),j) for j,(rr,o) in enumerate(near) if r['role']!=rr['role'])
        near_rows.append(dict(id=r['id'],role=r['role'],nearest_id=near[j][0]['id'],thumbnail_mae=v))
    save('near_duplicate',near_rows)
    files=[]
    for label,path in [('adaptive','adaptive_saab/Adaptive_Saab_Report.pdf'),('tiny','saab_tiny_defect/Research_Report.pdf'),('geometry','saab-geometry/Saab_Geometry_Report.pdf'),('motion','matched_motion/Matched_Motion_Report.pdf')]:
        f=HERE.parent/path;txt='\n'.join(page.extract_text() for page in PdfReader(f).pages)
        files.append(dict(source=path,bytes=f.stat().st_size,text_chars=len(txt),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    for name in ['Adaptive_Saab_Reproduce','Saab_Tiny_Defect_Reproduce']:
        z=Path('/tmp')/(name+'.zip')
        if z.exists():
            with zipfile.ZipFile(z) as pack:
                paths=[p for p in pack.namelist() if (repo/p).is_file() and p.endswith(('.py','.json','.csv','.npz'))]
                assert all(pack.read(p)==(repo/p).read_bytes() for p in paths)
                files.append(dict(source=name,bytes=z.stat().st_size,text_chars=f'{len(paths)} matching files',sha256=hashlib.sha256(z.read_bytes()).hexdigest()))
    save('source_audit',files)
    prev=HERE.parent/'adaptive_saab/results/pred';old=json.loads((prev/'names.json').read_text());new=json.loads((R/'pred/names.json').read_text());checks=[]
    for r in manifest:
        if r['role']=='fit':continue
        d=np.load(R/'pred'/(r['id']+'.npz'));p=np.load(prev/(r['id']+'.npz'))
        for n,ref in [('B1','M0'),('B2','multi_globalbase')]:
            a,b=new.index(n),old.index(ref);err=abs(d['s'][a]-p['s'][b]).max();same=(d['o'][a]==p['o'][b]).mean()
            assert err<2e-6
            checks.append(dict(id=r['id'],method=n,max_score_error=err,peak_agreement=same))
    save('reproduction',checks)
def example():
    peaks=[p for p in read(R/'locked_peaks.csv') if p['role']=='test' and p['method']=='B3a' and p['covers_box']=='0']
    peaks.sort(key=lambda p:-float(p['score']))
    imgs=[]
    for p in peaks[:4]:
        r=next(r for r in manifest if r['id']==p['id']);im=Image.fromarray(image(r,'image')).convert('RGB');x,y=map(lambda a:round(float(a)),(p['x'],p['y']));dr=ImageDraw.Draw(im)
        for a,b,A,B,c in boxes(r):dr.rectangle((a,b,A,B),outline='lime',width=2)
        dr.ellipse((x-4,y-4,x+4,y+4),outline='red',width=2)
        tile=im.crop((x-42,y-42,x+42,y+42)).resize((210,210),Image.Resampling.NEAREST);imgs.append((tile,p))
    canvas=Image.new('RGB',(210*len(imgs),244),'white');dr=ImageDraw.Draw(canvas)
    for j,(im,p) in enumerate(imgs):
        canvas.paste(im,(210*j,0));dr.text((210*j+4,216),f"{p['id']}  ({p['x']}, {p['y']})",fill='black')
    canvas.save(R/'false_positives.png')
def costs(ms,cal):
    import statistics
    scanner.evaluate_patch=project;rows=[]
    for n in ['B0','B1','B2','B3a','B3b','B3c','B5a','B5b','B5c']:
        scales=(11,) if n in ['B0','B1'] else S;name='B1' if n=='B2' else n
        def merge(maps,cs):
            vals=[maps[w][name]/(cs[w,name] if len(scales)>1 else 1) for w in scales]
            return {n:sum(vals)/len(vals)}
        scanner.fused=merge
        for r in [r for r in manifest if r['role']=='validation'][:5]:
            tick=time.process_time();t=image(r,'template');y=image(r,'image');_,d=registration(t,y);reg=time.process_time()-tick
            _,times=scanner.full(t,d['subpixel'][0],ms,cal,{w:[name] for w in scales})
            rows.append(dict(method=n,id=r['id'],load_register_s=reg,extract_s=times[0],restore_s=times[1],map_s=times[2],all_s=reg+sum(times),kernel_bytes=sum(v.nbytes for w in scales for v in ms[w][name]),process_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    save('cost',rows)
if __name__=='__main__':
    audit();ms,cal=load();synthetic(ms,cal);example();costs(ms,cal)
