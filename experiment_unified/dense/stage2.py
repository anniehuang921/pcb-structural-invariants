from cal2 import *
nn=['S7','S11','S13','A3','A4','A3raw','A4raw','A5']
def setup():
 return ([(s,load(s)[1]) for s in scales],np.array([json.loads((R/f'p95_{s}.json').read_text()) for s in scales])),nn
def mean(a):
 a=np.ascontiguousarray(a,float);out=np.empty_like(a);L.box7(V(a),V(out));return out[roi]
def ssim(x,y):
 x=x.astype(float);y=y.astype(float);u=mean(x);v=mean(y)
 return np.clip(1-(2*u*v+.01**2)*(2*(mean(x*y)-u*v)+.03**2)/((u*u+v*v+.01**2)*(mean(x*x)+mean(y*y)-u*u-v*v+.03**2)),0,2)
def multi(x,y,ms,t):
 models,c=ms;sp=[];energy=[];cost=cs=ce=0
 for s,m in models:
    tic=now();a=blocks(y,s,4);t['patch'+str(s)]=now()-tic
    ti=now();r=a-predict(a,m);t['predict'+str(s)]=now()-ti;cost+=now()-tic
    ti=now();sp.append(back(r,s));cs+=now()-ti;t['S'+str(s)]=now()-tic
    ti=now();energy.append(back(r,s,4,3));ce+=now()-ti
 ti=now();z=[a/b for a,b in zip(sp,c[:,0])];a3=sum(z)/3;t['A3']=cost+cs+now()-ti
 ti=now();a4=sum(a/b for a,b in zip(energy,c[:,1]))/3;t['A4']=cost+ce+now()-ti
 ti=now();ar=sum(sp)/3;t['A3raw']=cost+cs+now()-ti
 ti=now();br=sum(energy)/3;t['A4raw']=cost+ce+now()-ti
 ti=now();a5=ssim(x,y);t['A5']=now()-ti
 return z+[a3,a4,ar,br,a5]
def normal_part(index,npart):
 ms,_=setup();top={n:np.array([]) for n in nn};start=now();rows=[]
 for i,(rec,x,y) in enumerate(stream()):
    if i%npart!=index:continue
    for n,a in zip(nn,multi(x,y,ms,{})):
        top[n]=update(top[n],a,2351);rec[n]=a.max()
    rows.append(rec)
    if len(rows)%200==0:print(index,len(rows),now()-start,flush=True)
 write(R/f'calpart{index}.csv',rows);np.savez(R/f'top{index}.npz',**top)
def combine(npart):
 rows=sum((read(R/f'calpart{j}.csv') for j in range(npart)),[]);assert len({(r['id'],r['dx'],r['dy']) for r in rows})==4700
 c={n:np.nextafter(np.sort(np.concatenate([np.load(R/f'top{j}.npz')[n] for j in range(npart)]))[-2351],np.inf) for n in nn}
 (R/'normal2.json').write_text(json.dumps(c,indent=2));print(c)
if __name__=='__main__':
 if sys.argv[1]=='merge':combine(int(sys.argv[2]))
 else:normal_part(int(sys.argv[1]),int(sys.argv[2]))
