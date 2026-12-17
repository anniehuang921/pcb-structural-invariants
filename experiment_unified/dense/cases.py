from assess import *
from PIL import ImageDraw
def diagnose(job,n):
 rows=data('test',n,job);tau=json.loads((R/('normal.json' if job=='s1' else 'normal2.json')).read_text())[n]
 events=[];stats=[]
 for r,p,s,b,e in rows:
    i=r['id'];k=int((s>=tau).sum());a=match(range(k),e);z=np.load(H/f'{n}_{i}.npy',mmap_mode='r')
    for j,(x,y,X,Y,c) in enumerate(b):
        crop=z[max(y-12,0):Y-12,max(x-12,0):X-12]
        if not crop.size:continue
        peak=float(crop.max());reason='hit' if j in a else 'below' if peak<tau else 'competing' if any(j in e.get(l,()) for l in range(k)) else 'suppressed'
        stats.append(dict(id=i,box=j,method=n,gt_type=c,peak=peak,reason=reason))
        if j not in a:
            v,u=np.unravel_index(crop.argmax(),crop.shape);events.append(('miss',float(peak),i,max(x,12)+u,max(y,12)+v))
    for l in set(range(k))-set(a.values()):events.append(('FP',float(s[l]),i,*p[l]))
 cases=[]
 for kind in ['miss','FP']:
    sub=sorted([t for t in events if t[0]==kind],key=lambda z:(-z[1],z[2]))[:12]
    if not sub:continue
    canvas=Image.new('RGB',(3*96*2+12,12*104),'white')
    for idx,(_,score,i,u,v) in enumerate(sub):
        r=next(r for r,*_ in rows if r['id']==i);x,y=[decode(D/r[q])[0] for q in ['template','query']]
        z=np.pad(np.load(H/f'{n}_{i}.npy'),12);sl=np.s_[max(0,min(544,v-48)):max(0,min(544,v-48))+96,max(0,min(544,u-48)):max(0,min(544,u-48))+96]
        for j,f in enumerate([x,y,np.uint8(255*np.clip(z/max(tau,1e-8),0,1))]):
            canvas.paste(Image.fromarray(f[sl]).resize((96,96)),((idx%2)*300+j*96,idx//2*104))
        cases.append(dict(kind=kind,index=idx,id=i,method=n,x=u,y=v,score=score))
    canvas.crop((0,0,588,104*((len(sub)+1)//2))).save(R/f'{n}_{kind}.png')
 write(R/f'{n}_examples.csv',cases)
 return stats
if __name__=='__main__':
 for job,nn in [('s1',names),('s2',['A3','A4','A5'])][:int(sys.argv[1])]:write(R/(job+'_failure.csv'),sum([diagnose(job,n) for n in nn],[]))
