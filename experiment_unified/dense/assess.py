from core import *
from evaluate import edges,augment,match,metrics
from stage1 import names
def data(role,n,job):
 rows=[];grid=n.endswith('_grid');key=n.split('_')[0]
 for r in read('../protocol/manifest.csv'):
    if r['role']!=role:continue
    with np.load(R/job/role/(r['id']+'.npz')) as a:
        if grid:
            s=a[key+'g'];ii=np.argsort(-s,kind='stable');used=[];mask=set()
            for j in ii:
                j=int(j)
                if j in mask:continue
                used.append(j);mask.update([j-56,j+56,j-1 if j%56 else j,j+1 if j%56<55 else j])
            p=fixed()[used];s=s[used]
        else:
            ix=a[key+'i'];s=a[key+'s'];p=np.c_[ix%616+12,ix//616+12]
    b=np.loadtxt(D/r['annotation'],dtype=int,ndmin=2)
    rows.append((r,p,s.astype(float),b,edges(p,b)))
 return rows
def run(role,job='s1'):
 if job=='s1':methods=names+['A1q','A2q'];normal=json.loads((R/'normal.json').read_text())
 elif job=="o":
    from overlap import on
    methods=on;normal=json.loads((R/"normal_o.json").read_text())
 else:
    from stage2 import nn
    methods=nn;normal=json.loads((R/'normal2.json').read_text())
 folder=R/job;dst=folder/role;res=[];cases=[];hits=[];lock={} if role=='validation' else json.loads((folder/'lock.json').read_text())
 for n in methods+[m+'_grid' for m in methods if job!="o" and not m.endswith("q")]:
    rows=data(role,n,job);G=sum(len(b) for _,_,_,b,_ in rows);N=len(rows)
    scores=[];inc=[]
    for r,p,s,b,e in rows:
        owner={};z=np.zeros(len(s),int)
        for j in sorted(e):z[j]=augment(j,e,owner,set())
        scores.append(s);inc.append(z)
    s=np.concatenate(scores);idx=np.argsort(-s,kind='stable');z=s[idx]
    ends=np.flatnonzero(np.r_[np.diff(z)!=0,True]);tp=np.r_[0,np.cumsum(np.concatenate(inc)[idx])[ends]];fp=np.r_[0,ends+1]-tp
    th=np.r_[np.inf,z[ends]];j=np.argmax(np.where(fp<=.5*N,tp,-1));tau=float(th[j])
    np.savez_compressed(dst/(n+'_curve.npz'),threshold=th,tp=tp,fp=fp,recall=tp/G,fpi=fp/N)
    if role=='validation':lock[n]=tau
    points={'curve':tau,'valGT':lock[n],'top1':1,'top3':3,'top5':5}
    if n in normal:points['normal']=normal[n]
    for op,t in points.items():
        total=h=0
        for r,p,s,b,e in rows:
            k=int(t) if op.startswith('top') else int(np.searchsorted(-s,-t,side='right'))
            a=match(range(k),e);h+=len(a);total+=k
            cases.append(dict(method=n,op=op,id=r['id'],group=r['group'],gt=len(b),tp=len(a),fp=k-len(a),matches=' '.join(f'{m}:{v}' for m,v in sorted(a.items()))))
            if op in ['normal','curve','valGT'] and n in normal:
                for m,(x,y,X,Y,c) in enumerate(b):
                    hits.append(dict(method=n,op=op,id=r['id'],group=r['group'],box=m,type=c,area=(X-x)*(Y-y),hit=int(m in a),rank=a[m]+1 if m in a else ''))
        if op=='curve':assert h==tp[j] and total-h==fp[j]
        res.append(dict(method=n,op=op,N=N,GT=G,**metrics('' if op.startswith('top') else t,h,total,N,G)))
    print(n,res[-len(points)]['tp'],flush=True)
 if role=='validation':(folder/'lock.json').write_text(json.dumps(lock))
 write(dst/'metrics.csv',res);write(dst/'cases.csv',cases);write(dst/'gt.csv',hits)
if __name__=='__main__':run(*sys.argv[1:])
