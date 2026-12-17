from pathlib import Path
import sys,os,subprocess,itertools,hashlib
out=Path(__file__).resolve().parent
root=out.parent
os.chdir(root/'dense')
sys.path[:0]=[str(root/'src'),str(root/'dense')]
os.environ.setdefault('CACHE','/tmp/unified_dense_maps')
from stage2 import setup,multi,read,write,sha,nms,D,H
import numpy as np
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
P=Path('results/s2/test')
manifest={r['id']:r for r in read('../protocol/manifest.csv')}
def img(i,k):
 r=manifest[i];a=np.array(Image.open(D/r[k]).convert('L'))
 assert sha(a.tobytes())==r[k+'_hash']
 return a
methods=['A4','A3']
T={r['method']:float(r['threshold']) for r in read(P/'metrics.csv') if r['op']=='curve' and r['method'] in methods}
hits={m:{(r['id'],int(r['box'])):int(r['hit']) for r in read(P/'gt.csv') if r['method']==m and r['op']=='curve'} for m in methods}
cases={};pool={};counts={};used=set()
for i,r in manifest.items():
 if r['role']!='test':continue
 boxes=np.loadtxt(D/r['annotation'],dtype=int,ndmin=2)
 for j,(l,t,u,v,c) in enumerate(boxes):
  tag=tuple(hits[m][i,j] for m in methods)
  counts[tag]=counts.get(tag,0)+1
  x=(l+u)//2-48;y=(t+v)//2-48
  if min(x,y)<12 or max(x,y)>532 or max(u-l,v-t)>64:continue
  if sum(a<x+96 and b<y+96 and d>x and e>y for a,b,d,e,_ in boxes)!=1:continue
  pool.setdefault(tag,[]).append(((u-l)*(v-t),i,j,x,y,l,t,u,v,c))
print(T,counts)
assert sum(counts.values())==1467
models,names=setup()
rows=[]
for tag in [(0,1),(1,1),(1,0)]:
 cand=pool[tag];med=np.median([a[0] for a in cand])
 area,i,j,x,y,l,t,u,v,c=min((a for a in cand if a[1] not in used),key=lambda a:(abs(a[0]-med),a[1],a[2]))
 used.add(i);print(tag,len(cand),med,i,j,x,y,l,t,u,v,c)
 a,b=[img(i,k) for k in ['template','query']]
 maps=dict(zip(names,multi(a.astype('f')/255,b.astype('f')/255,models,{})))
 data=np.load(out/'points'/(i+'.npz'))
 for suffix in 'is':np.testing.assert_allclose(data['A3'+suffix],data['rc_'+suffix],atol=1e-10,rtol=0)
 crop=np.s_[y:y+96,x:x+96];z={};marks={}
 for m,hit in zip(methods,tag):
  A=maps[m];cache=H/(m+'_'+i+'.npy')
  if cache.exists():np.testing.assert_allclose(A,np.load(cache),rtol=0,atol=1e-10)
  ix=data[m+'i'];sc=data[m+'s'];err=np.max(abs(A.ravel()[ix]-sc));assert err<1e-10
  ii=ix[sc>=T[m]];np.testing.assert_array_equal(nms(A,T[m]),ii)
  alarms=[(12+int(p%616),12+int(p//616)) for p in ii]
  assert any(l<=X<u and t<=Y<v for X,Y in alarms)==bool(hit)
  marks[m]=[(X-x,Y-y) for X,Y in alarms if x<=X<x+96 and y<=Y<y+96]
  z[m]=A[y-12:y+84,x-12:x+84]
  rows.append(dict(id=i,box=j,cls=c,xyxy=str(tuple(map(int,[l,t,u,v]))),crop_xy=str((int(x),int(y))),method=m,threshold=T[m],hit=hit,alarms_xy_score=[(int(X+x),int(Y+y),float(z[m][Y,X])) for X,Y in marks[m]],max_crop=z[m].max(),max_error=err,source=manifest[i]['query'],labels=manifest[i]['annotation']))
 cases[i]=(b[crop],(l-x,t-y,u-l,v-t),z,marks,x,y)
write(out/'samples.csv',rows)
def label(x,y,s,size=10,bold=False):
 pdf.setFillColor('#182938');pdf.setFont('Helvetica-Bold' if bold else 'Helvetica',size);pdf.drawCentredString(x,y,s)
def raster(a,x,y,w=96,h=96):
 im=Image.fromarray(a.astype('uint8'))
 pdf.drawImage(ImageReader(im),x,y,w,h)
def color(v,palette):
 return np.stack([np.interp(v,np.linspace(0,1,len(row)),row) for row in np.array(palette).T],-1)
def box(x,y,w,h):
 for col,sw in [('#000000',2.2),('#4dfafa',1.15)]:
  pdf.setStrokeColor(col);pdf.setLineWidth(sw);pdf.rect(x,y,w,h)
def point(x,y):
 for col,sw in [('#000000',3),('#ffffff',1.5)]:
  pdf.setStrokeColor(col);pdf.setLineWidth(sw);pdf.circle(x,y,3.2)
def save(name):
 pdf.showPage();pdf.save()
 subprocess.run(['gs','-q','-dBATCH','-dNOPAUSE','-sDEVICE=png16m','-dTextAlphaBits=4','-dGraphicsAlphaBits=4','-r432','-sOutputFile='+str(out/(name+'.png')),str(out/(name+'.pdf'))],check=True)

heat=[[10,9,32],[55,17,93],[128,34,107],[200,59,75],[248,136,41],[255,250,164]]
pdf=Canvas(str(out/'aggregation.pdf'),pagesize=(490,352),invariant=1)
for k,s in enumerate(['Test PCB','Ground truth','Window RMS','Pixel-wise']):label(142+99*k,339,s,11,True)
for n,(i,(b,(l,t,w,h),z,marks,x,y)) in enumerate(cases.items()):
 Y=238-99*n
 label(46,Y+59,['Pixel-wise only','Both hit','RMS only'][n],10,True)
 label(46,Y+44,i,10)
 label(46,Y+31,['Mousebite','Open','Copper'][n],9)
 for k in range(4):
  X=94+99*k;m=methods[k-2]
  raster(b if k<2 else color(z[m]/T[m]/1.5,heat),X,Y)
  pdf.setStrokeColor("#adb7c1");pdf.setLineWidth(.4);pdf.rect(X,Y,96,96)
  if k:box(X+l,Y+96-t-h,w,h)
  if k>=2:
   for a,d in marks[m]:point(X+a+.5,Y+95.5-d)
box(6,18,11,9);label(40,19,'GT box',10);point(77,22);label(116,19,'NMS alarm',10)
label(225,19,'Score / method threshold',10)
raster(color(np.linspace(0,1,450)[None,:],heat),307,19,174,10)
for k,s in enumerate(['0','0.5','1.0','1.5']):
 label(307+58*k,6,s,9,k==2)
 if k==2:
  pdf.setStrokeColor('#ffffff');pdf.setLineWidth(1);pdf.line(423,19,423,29)
save('aggregation')
if '--main' in sys.argv:sys.exit()
U=np.load('models/saab11.npz')['U']
assert sha(U.tobytes())==next(r['basis'] for r in read('results/equivalence.csv') if r['n']=='57000' and r['s']=='11')
sw=np.lib.stride_tricks.sliding_window_view
samples=[]
for key,group in itertools.groupby(read('results/corruption.csv'),key=lambda r:r['id']):
 assert manifest[key]['role']=='fit'
 patches=sw(img(key,'template'),(11,11))
 samples.extend([patches[int(r['y'])-5,int(r['x'])-5].copy() for r in group])
assert len(samples)==57000
cov=np.cov((np.array(samples).reshape(-1,121).astype('f')/255@U[1:].T).T)
eig=np.diag(cov)
off=abs(cov-np.diag(eig)).max()
print('basis',sha(U.tobytes()),eig[:3],off)
assert off<1e-10 and np.all(np.diff(eig)<=1e-10)
write(out/'ac.csv',[dict(ac=j+1,eigenvalue=v) for j,v in enumerate(eig)])
i=next(iter(cases));_,(l,t,w,h),_,_,x,y=cases[i]
fields=[]
for key in ['template','query']:
 a=img(i,key);p=sw(a,(11,11))[y-5:y+91,x-5:x+91].reshape(-1,121)
 fields.append((a[y:y+96,x:x+96],(p.astype('f')/255@U[:4].T).reshape(96,96,4)))
div=[[29,66,151],[92,170,213],[250,250,248],[230,128,87],[148,28,44]]
pdf=Canvas(str(out/'saab.pdf'),pagesize=(548,258),invariant=1)
for k,s in enumerate(['Input','DC','AC 1','AC 2','AC 3']):
 X=55+99*k;label(X+48,244,s,11,True)
 if k:
  lim=11 if k==1 else np.ceil(max(abs(f[:,:,k-1]).max() for _,f in fields)*10)/10
  palette=[[0,0,0],[255,255,255]] if k==1 else div
  raster(color(np.linspace(0,1,200)[None,:],palette),X+9,18,78,7)
  for d,q in enumerate((['0','','11'] if k==1 else ['-%g'%lim,'0','+%g'%lim])):label(X+9+39*d,6,q,9)
 for n,(a,f) in enumerate(fields):
  Y=137-99*n
  if k==0:label(27,Y+46,['Template','Test'][n],10,True)
  raster(a if not k else color(f[:,:,k-1]/lim if k==1 else .5+.5*f[:,:,k-1]/lim,palette),X,Y)
  pdf.setStrokeColor('#adb7c1');pdf.setLineWidth(.4);pdf.rect(X,Y,96,96)
  if not k:box(X+l,Y+96-t-h,w,h)
label(103,14,i,10)
save('saab')
