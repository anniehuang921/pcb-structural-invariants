from learn import *
from PIL import ImageDraw
from collections import defaultdict
import platform,resource,zipfile
def audit():
    from pypdf import PdfReader
    rows=[]
    for f in ['nuisance_saab/Nuisance_Saab_Report.pdf','adaptive_saab/Adaptive_Saab_Report.pdf','saab_tiny_defect/Research_Report.pdf','saab-geometry/Saab_Geometry_Report.pdf']:
        p=PdfReader(E/f);txt=''.join(x.extract_text() for x in p.pages);rows.append(dict(source=f,check=len(txt),sha256=hashlib.sha256((E/f).read_bytes()).hexdigest()))
    z=Path('/tmp/Nuisance_Saab_Reproduce.zip')
    if z.exists():
        with zipfile.ZipFile(z) as fs:
            names=[n for n in fs.namelist() if (D.parent/n).is_file() and n.endswith(('.py','.json','.npz','.csv'))];assert all(fs.read(n)==(D.parent/n).read_bytes() for n in names)
        rows.append(dict(source=z.name,check=len(names),sha256=hashlib.sha256(z.read_bytes()).hexdigest()))
    write(R/'prior_audit.csv',rows)
    rows=[];reg=[];f=np.load('/tmp/pcb_supervised_train.npz');U=transforms();stats=json.loads((M/'stats.json').read_text())
    x=f['delta'][:1000];ctx=f['context'][:1000];v=feat(x,ctx,('pixel',S,'s',False),U,stats)
    for rep in ['saab','dct']:
        m=np.load(M/(rep+'_7-11-13_s_lr_0.001.npz'));w=m['w'];weights=[];off=0
        for s in S:
            weights.extend(U[s,rep].T@w[off:off+s*s]);off+=s*s
        logits=score(feat(x,ctx,(rep,S,'s',False),U,stats),m)
        err=abs(v@weights+m['b']-logits).max();assert err<1e-3
        reg.append(dict(rep=rep,max_logit_error=err,norm_difference=abs(np.linalg.norm(weights)-np.linalg.norm(w))))
    write(R/'orthogonal_identity.csv',reg)
    for r in read(D/'split_manifest.csv'):
        if r['role'] in ['test','validation']:continue
        t,y,sh,a,g=pair(r);f=(t>=128)!=(y>=128)
        for k,(x,z,X,Z,cl) in enumerate(gt(r)):
            x,z,X,Z=np.rint(np.array([x,z,X,Z])-np.tile(sh,2)).astype(int).clip(0,640);part=f[z:Z,x:X]
            rows.append(dict(id=r['id'],role=r['role'],box=k,type=cl,changed_proxy=part.sum(),unchanged_fraction=1-part.mean(),p90=np.quantile(np.linalg.norm(a[:,3:]-sh[::-1],axis=1),.9) if len(a) else '',accepted=g['accepted']))
    write(R/'development_box_quality.csv',rows)
def uncertainty():
    tmp=Path('/tmp/pcb_sup_pred/test');names=json.loads((tmp/'names.json').read_text());lock=json.loads((R/'locked.json').read_text());fam=lock['family'];win=lock['winner']
    pairs=[(win,'S0_common'),(win,'raw_abs'),(win,'pixel'+win[4:]),(win,'dct'+win[4:]),(fam['S2'],fam['S1']),(fam['S3'],fam['S1']),('saab_7-11-13_a_lr_0.001','saab_7_a_lr_0.001'),(fam['S2'],'saab_7-11-13_sa_lr_0.001'),(fam['S3'],'saab_7-11-13_sa_lr_0.001'),(win,'S0_native')]
    items=[r for r in read(D/'split_manifest.csv') if r['role']=='test'];N=len(items);g,gi=np.unique([r['group'] for r in items],return_inverse=True);G=np.array([len(gt(r)) for r in items]);rng=np.random.default_rng(1210)
    wts={'group':rng.multinomial(len(g),np.ones(len(g))/len(g),1200)[:,gi],'image':rng.multinomial(N,np.ones(N)/N,1200)}
    ds=[dict(np.load(tmp/(r['id']+'.npz'))) for r in items];value={};rows=[];coverage=[]
    for n in sorted(set(sum(([a,b] for a,b in pairs),[]))):
        j=names.index(n);events=[];locked=[]
        for i,(r,d) in enumerate(zip(items,ds)):
            p=d['native' if n=='S0_native' else 'p'];s=d['s'][j];e=adjacency(p,gt(r));o={};fp=0
            locked.append(len(matching(np.flatnonzero(s>=lock['thresholds'][n][0]),e)))
            if n==win:coverage.append(dict(id=r['id'],gt=G[i],coverable=len(matching(np.arange(len(p)),e))))
            for k in np.argsort(-s,kind='stable'):
                h=int(add(k,e,o,set()));fp+=1-h;events.append((s[k],i,h))
                if fp>max(N,len(g)*np.bincount(gi).max())*.5:break
        events.sort(reverse=True);sc,ix,hit=np.array(events).T;ends=np.flatnonzero(np.r_[np.diff(sc)!=0,True]);ix=ix.astype(int)
        for unit,wt in wts.items():
            unique,inv=np.unique(wt,axis=0,return_inverse=True);out=[]
            for w in unique:
                weights=w[ix];cum=np.cumsum(weights*hit)[ends];false=np.cumsum(weights*(1-hit))[ends];k=np.searchsorted(false,w.sum()*.5,side='right')
                out.append(cum[k-1]/(w@G) if k else 0.)
            value[n,unit,'curve05']=np.array(out)[inv];value[n,unit,'locked05']=(wt@locked)/(wt@G)
    for a,b in pairs:
        for u in wts:
            for op in ['curve05','locked05']:
                delta=value[a,u,op]-value[b,u,op];lo,hi=np.quantile(delta,[.025,.975]);rows.append(dict(method=a,reference=b,unit=u,op=op,lo=lo,hi=hi))
    write(R/'bootstrap.csv',rows);write(R/'candidate_coverage.csv',coverage)
def visual():
    win=json.loads((R/'locked.json').read_text())['winner'];rows=[r for r in read(R/'test_failures.csv') if r['method']==win]
    items={r['id']:r for r in read(D/'split_manifest.csv')};imgs=[]
    for kind in ['outside_box','miss']:
        seen=set()
        for r in rows:
            if r['kind']!=kind or r['id'] in seen:continue
            seen.add(r['id']);rec=items[r['id']];p=np.rint([float(r['x']),float(r['y'])]).astype(int);im0=Image.fromarray(im(rec,'query')).convert('RGB');dr=ImageDraw.Draw(im0)
            for x,y,X,Y,cl in gt(rec):dr.rectangle((x,y,X,Y),outline='lime',width=2)
            if kind=='outside_box':dr.ellipse((*tuple(p-3),*tuple(p+3)),outline='red',width=2)
            imgs.append((im0.crop((*tuple(p-32),*tuple(p+32))).resize((155,155),Image.Resampling.NEAREST),kind+' '+r['id']))
            if len(seen)==3:break
    out=Image.new('RGB',(3*155,2*177),'white');dr=ImageDraw.Draw(out)
    for i,(a,s) in enumerate(imgs):x=i%3*155;y=i//3*177;out.paste(a,(x,y));dr.text((x+3,y+157),s,fill='black')
    out.save(R/'failure_examples.png')
if __name__=='__main__':
    if sys.argv[-1]=='audit':audit()
    else:uncertainty();visual()
