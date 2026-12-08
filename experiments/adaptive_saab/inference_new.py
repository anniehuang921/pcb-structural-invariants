from models import *
from numpy.lib.stride_tricks import sliding_window_view as windows
import resource
BASE=['globalbase','fourbase','four17','four91','pixelsbase','intensitybase','shufbase','distance','global17','global91']
SINGLE=BASE+['twobase','M1a','M1b','M1c','M1c17','M1c91','scale','linear_gain','pixNL']
PRIMARY={'M0':'globalbase','M2a':'twobase','M2b':'fourbase','M2_pixel':'pixelsbase','M2_shuf':'shufbase','M2_intensity':'intensitybase'}
def fused(maps,cal):
    out=dict(maps[11])
    for name in maps[7]:
        stack=np.stack([maps[w][name]/cal[w,name] for w in SCALES])
        out['multi_'+name]=stack.mean(0)
        if name=='fourbase':
            out['multi_max']=stack.max(0);out['multi_agree']=stack.min(0)
    for n,k in PRIMARY.items():
        if k in out:out[n]=out.pop(k)
    if 'multi_fourbase' in out:out['M2c']=out.pop('multi_fourbase')
    return out
def calibrate(ms):
    dat=np.load(OLD/'results/synthetic_validation.npz')['images']
    xy=np.array([[int(r['px'])-int(r['ox']),int(r['py'])-int(r['oy'])] for r in read(OLD/'results/synthetic_validation.csv')])
    cal={}
    for w in SCALES:
        v=evaluate_patch(ms[w],crop(dat[0],w),crop(dat[1],w),xy,BASE)
        for n,a in v.items():cal[w,n]=max(1.,np.quantile(abs(a),.95))
    return cal
def full(t,y,ms,cal,subset=None):
    maps={};times=np.zeros(3);ys=np.arange(5,635,4);ny=len(ys);px,py=np.meshgrid(ys,ys)
    coords=np.column_stack([px.ravel(),py.ravel()]);shape=t.shape
    for w in SCALES:
        names=(SINGLE if w==11 else BASE) if subset is None else subset.get(w,[])
        maps[w]={}
        if not names:continue
        start=time.process_time()
        rad=w//2;pad=max(0,rad-5);offset=5+pad-rad
        def blocks(im):return windows(np.pad(im,pad,mode='edge'),(w,w))[offset::4,offset::4][:ny,:ny]
        tx,qy=blocks(t),blocks(y);h,k=np.array(shape)+2*pad
        weights=np.zeros((h,k));res={n:np.zeros((h,k)) for n in names}
        for i in range(w):
            for j in range(w):weights[offset+i:offset+i+4*ny:4,offset+j:offset+j+4*ny:4]+=1
        times[0]+=time.process_time()-start
        for lo in range(0,ny,16):
            hi=min(lo+16,ny);start=time.process_time()
            x=tx[lo:hi].reshape(-1,w*w).astype(float);q=qy[lo:hi].reshape(x.shape).astype(float)
            times[0]+=time.process_time()-start;start=time.process_time()
            v=evaluate_patch(ms[w],x,q,coords[lo*ny:hi*ny],names)
            times[1]+=time.process_time()-start;start=time.process_time()
            for n,a in v.items():
                z=a.reshape(hi-lo,ny,w,w)
                for i in range(w):
                    for j in range(w):res[n][offset+i+4*lo:offset+i+4*hi:4,offset+j:offset+j+4*ny:4]+=z[:,:,i,j]
            times[2]+=time.process_time()-start
        start=time.process_time()
        for n,a in res.items():maps[w][n]=abs(a/np.maximum(1,weights))[pad:pad+shape[0],pad:pad+shape[1]]
        times[2]+=time.process_time()-start
    start=time.process_time();out=fused(maps,cal)
    pred={}
    for n,a in out.items():
        tiles=a[12:628,12:628].reshape(56,11,56,11).transpose(0,2,1,3).reshape(-1,121).round(7)
        o=tiles.argmax(1);pred[n]=(tiles[np.arange(len(o)),o],o.astype('uint8'))
    times[2]+=time.process_time()-start
    return pred,times
def main():
    ms={w:load(w) for w in SCALES};cal=calibrate(ms);save('scale_cal',[dict(w=w,name=n,scale=v) for (w,n),v in cal.items()])
    folder=R/'pred';folder.mkdir(exist_ok=True);timing=[];regs=[]
    for r in manifest:
        if r['role']=='fit':continue
        tick=time.process_time();t=image(r,'template');y=image(r,'image');io=time.process_time()-tick
        tick=time.process_time();a,v=registration(t,y);q,g=v['subpixel'];elapsed=time.process_time()-tick
        after=a[:,3:]-np.array([g['dy'],g['dx']]) if len(a) else np.empty((0,2))
        regs.append(dict(id=r['id'],role=r['role'],**g,before_p90=np.quantile(np.linalg.norm(a[:,3:],axis=1),.9) if len(a) else '',after_p90=np.quantile(np.linalg.norm(after,axis=1),.9) if len(a) else ''))
        pred,cost=full(t,q,ms,cal)
        if r['role']=='test':
            with np.load(OLD/'results/pred_11'/(r['id']+'.npz')) as old:
                j=json.loads((OLD/'results/pred_11/methods.json').read_text()).index('M1_A')
                assert np.max(abs(pred['M0'][0]-old['scores'][j]))<2e-6
        names=list(pred);np.savez_compressed(folder/(r['id']+'.npz'),s=[pred[n][0] for n in names],o=[pred[n][1] for n in names],shift=[g['dx'],g['dy']])
        timing.append(dict(id=r['id'],io=io,registration=elapsed,patch_extract=cost[0],transform_restore=cost[1],map_score=cost[2]))
    (folder/'names.json').write_text(json.dumps(names));save('timing',timing);save('registration',regs)
if __name__=='__main__':main()
