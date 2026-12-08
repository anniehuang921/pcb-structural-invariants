"""Run primary scale first. Pass the official DeepPCB checkout path."""
import csv,itertools,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from features import scores

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'finite-field'
sys.path.insert(0,str(PARENT))
import pcb
OUT=HERE/'results'
def read(f):return list(csv.DictReader(Path(f).open()))
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');writer.writeheader();writer.writerows(rows)
def cutoff(a):
    a=np.asarray(a)
    return max(0.,float(np.partition(a,-7)[-7])) if len(a)>6 else 0.
def centers(t,w):
    ny,nx=(np.array(t.shape)-16)//w
    y,x=np.indices((ny,nx));return np.stack((8+w//2+x.ravel()*w,8+w//2+y.ravel()*w),axis=1)
def assign(pts,boxes):
    owner={}
    def visit(i,seen):
        x,y=pts[i]
        for j,(a,b,c,d,_) in enumerate(boxes):
            if j in seen or not (a<=x<c and b<=y<d):continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen):
                owner[j]=i;return True
        return False
    for i in range(len(pts)):visit(i,set())
    return owner
def risk(s,taus):
    ratios=np.where(s[:,:3]>0,(1+s[:,:3])/(1+taus[:3]),0.)
    return np.sort(ratios,axis=1)[:,::-1]

def main():
    OUT.mkdir(exist_ok=True)
    manifest=read(PARENT/'results/manifest.csv')
    rows=[r for r in manifest if r['role']!='fit']
    old={(int(r['w']),r['policy'],r['method'],r['id']):r for r in read(PARENT/'results/e3_images.csv') if r['op']=='locked'}
    samples={}; summary=[];case=[];boxes_log=[];points=[];dist=[];thresholds=[];overlap=[];lat=[];masks=[];rawscores={}
    for r in rows:
        t,y=pcb.inputs(r);start=time.process_time();_,variants=pcb.registration(t,y)
        samples[r['id']]=(t,variants,time.process_time()-start)
    for w in (11,7,9,13):
        features={}
        for r in rows:
            ident=r['id'];t,variants,rt=samples[ident];x=pcb.tiles(t,w);cache={}
            for pol,(q,g) in variants.items():
                geo=(g['dx'],g['dy'])
                if geo not in cache:
                    start=time.process_time();s,ok=scores(x,pcb.tiles(q,w));cache[geo]=(s,ok,time.process_time()-start)
                s,ok,sec=cache[geo];features[ident,pol]=s,ok
                if w==11:
                    rawscores[ident+'_'+pol]=np.column_stack((s,ok)).astype('float32')
                    lat.append(dict(id=ident,role=r['role'],policy=pol,registration_s=rt,all_features_s=sec))
        for pol in pcb.POL:
            cal=np.concatenate([features[r['id'],pol][0] for r in rows if r['role']=='cal'])
            taus=np.array([cutoff(a) for a in cal.T]);cut=np.array([cutoff(a) for a in risk(cal,taus).T])
            thresholds.append(dict(w=w,policy=pol,H1=taus[0],H2=taus[1],H3=taus[2],RMS=taus[3],
                                   matched_OR=cut[0],matched_2=cut[1],matched_3=cut[2]))
            for r in rows:
                ident=r['id'];role=r['role'];t,variants,_=samples[ident];g=variants[pol][1]
                xy=centers(t,w);s,ok=features[ident,pol];a=s[:,:3]>taus[:3];d=a.sum(1);riskmap=risk(s,taus)
                models={'M1':a[:,0],'M2':a[:,1],'M3':a[:,2],'M4':d>=1,'M5':d>=2,'M6':d>=3,
                        'M7':(np.repeat(a[:,0:1],3,axis=1).sum(1)>=2),'RMS_center':s[:,3]>taus[3]}
                for j in range(3):models['matched_D'+str(j+1)]=riskmap[:,j]>cut[j]
                pred={k:xy[v] for k,v in models.items()}
                if w==11 and role!='cal':
                    for name,om in [('M0','gf_both'),('historical_diff','diff')]:
                        v=old[w,pol,om,ident];p=json.loads(v['pts'])
                        pred[name]=np.array([item[1:] for item in p],dtype=float).reshape(-1,2)
                    nx=(t.shape[1]-16)//w
                    gf=np.zeros(len(d),bool)
                    for px,py in pred['M0']:gf[int((py-8)//w)*nx+int((px-8)//w)]=True
                    for name,keep in [('GF_center',gf),('D2_or_GF',(d>=2)|gf),('D2_and_GF',(d>=2)&gf)]:pred[name]=xy[keep]
                # Only here read the held-out labels.
                boxes=np.loadtxt(pcb.ROOT/'PCBData'/r['annotation'],dtype=int,ndmin=2) if role=='test' else []
                coord=xy+np.array([g['dx'],g['dy']]);intersects=np.zeros(len(xy),bool)
                for l,b,rr,bb,_ in boxes:
                    intersects|=(coord[:,0]-w//2<rr)&(coord[:,0]+w//2+1>l)&(coord[:,1]-w//2<bb)&(coord[:,1]+w//2+1>b)
                if w==11:
                    bits=a.astype(int)@np.array([1,2,4])
                    for part,sel in [('all',np.ones(len(xy),bool)),('overlap',intersects),('outside',~intersects)]:
                        if not sel.any():continue
                        for pattern,n in enumerate(np.bincount(bits[sel],minlength=8)):
                            masks.append(dict(id=ident,role=role,policy=pol,part=part,mask=pattern,n=n))
                        for j,m in enumerate(['H1','H2','H3','RMS']):
                            v=s[sel,j]
                            dist.append(dict(id=ident,role=role,policy=pol,part=part,H=m,n=len(v),mean=v.mean(),
                                q50=np.quantile(v,.5),q90=np.quantile(v,.9),q99=np.quantile(v,.99),max=v.max(),
                                width_eligible=int(ok[sel].sum())))
                for method,pts in pred.items():
                    world=pts+[g['dx'],g['dy']]; matched=assign(world,boxes)
                    case.append(dict(w=w,policy=pol,role=role,id=ident,method=method,hits=len(matched),
                                     alerts=len(pts),gt=len(boxes),fp=len(pts)-len(matched)))
                    if w==11 and role=='test':
                        for j,(l,b,rr,bb,cl) in enumerate(boxes):
                            boxes_log.append(dict(id=ident,policy=pol,method=method,box=j,cl=cl,
                                x1=l,y1=b,x2=rr,y2=bb,hit=int(j in matched)))
                        if pol=='subpixel':
                            points.append(dict(id=ident,method=method,xy_query=json.dumps(world.tolist()),
                                               matched_points=json.dumps(matched)))
        print('completed',w,flush=True)
    np.savez_compressed(OUT/'tile_scores_11.npz',**rawscores)
    for n,v in [('images',case),('boxes',boxes_log),('predictions',points),('distributions',dist),('thresholds',thresholds),
                ('overlap_counts',masks),('timing',lat)]:save(n,v)
    groups=defaultdict(list)
    for r in case:groups[r['w'],r['policy'],r['role'],r['method']].append(r)
    for k,items in groups.items():
        hits,alerts,gt,fp=[sum(r[m] for r in items) for m in ('hits','alerts','gt','fp')]
        summary.append(dict(zip(('w','policy','role','method'),k),images=len(items),hits=hits,alerts=alerts,gt=gt,
                    recall=hits/gt if gt else '',precision=hits/alerts if alerts else '',fp_image=fp/len(items)))
    save('summary',summary)
if __name__=='__main__':main()
