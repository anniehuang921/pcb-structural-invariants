from learn import *
import resource
def s0(y,p,pack):
    # Same overlapping signed restoration readout as B2, sampled at common proposals.
    fused=0
    for w in S:
        pad=max(0,w//2-5);off=5+pad-w//2;raw=np.pad(y,pad,mode='edge');v=windows(raw,(w,w))[off::4,off::4][:158,:158]
        a=np.zeros(raw.shape);count=np.zeros_like(a)
        for lo in range(0,158,16):
            hi=min(lo+16,158);z=(v[lo:hi].reshape(-1,w*w).astype(float)@pack['A'+str(w)]+pack['c'+str(w)]).reshape(hi-lo,158,w,w)
            for i in range(w):
                for j in range(w):
                    sl=np.s_[off+4*lo+i:off+4*hi+i:4,off+j:off+632+j:4]
                    a[sl]+=z[:,:,i,j];count[sl]+=1
        fused=fused+abs(a/np.maximum(count,1))[pad:pad+640,pad:pad+640]/pack['q'+str(w)]/3
    grid=fused[12:628,12:628].reshape(56,11,56,11).transpose(0,2,1,3).reshape(-1,121)
    off=grid.argmax(1);row,col=np.divmod(np.arange(len(p)),56)
    return fused[p[:,1],p[:,0]],grid.max(1),np.c_[12+col*11+off%11,12+row*11+off//11]
def scan(role,allowed=None):
    catalog=json.loads((M/'catalog.json').read_text());catalog=[x for x in catalog if allowed is None or x['name'] in allowed]
    U=transforms();stats=json.loads((M/'stats.json').read_text());models={e['name']:dict(np.load(M/(e['name']+'.npz'))) for e in catalog}
    pack=dict(np.load(M/'S0.npz'));tmp=Path('/tmp/pcb_sup_pred')/role;tmp.mkdir(exist_ok=True,parents=True);names=['S0_common','S0_native','proposal','raw_abs']+[e['name'] for e in catalog]
    (tmp/'names.json').write_text(json.dumps(names))
    qa=[];cost=[];boxqa=[]
    for r in read(D/'split_manifest.csv'):
        if r['role']!=role:continue
        tic=time.process_time();t,y,shift,a,g=pair(r);reg=time.process_time()-tic
        tic=time.process_time();p,pr=centers(t,y);d=y.astype(np.int16)-t;dc=patches(d,p,13);ctx=patches(t,p,13);common=time.process_time()-tic
        tic=time.process_time();base,native,pnative=s0(y,p,pack);bt=time.process_time()-tic
        pred=[base,native,pr,abs(dc).mean(1)];cached={}
        for e in catalog:
            tic=time.process_time();spec=e['rep'],tuple(e['scales']),e['mode'],e['context']
            if spec not in cached:
                cached.clear();X=feat(dc,ctx,spec,U,stats);cached[spec]=(X,time.process_time()-tic)
            X,extract=cached[spec];tic=time.process_time();pred.append(score(X,models[e['name']]));cl=time.process_time()-tic
            cost.append(dict(id=r['id'],method=e['name'],registration_s=reg,proposal_s=common,feature_s=extract,model_s=cl,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        cost.append(dict(id=r['id'],method='S0_common',registration_s=reg,proposal_s=common,feature_s=0,model_s=bt,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        np.savez(tmp/(r['id']+'.npz'),s=np.array(pred,dtype='f'),p=(p+shift).astype('f'),native=(pnative+shift).astype('f'))
        qa.append(dict(id=r['id'],group=r['group'],**g,p90_residual=np.quantile(np.linalg.norm(a[:,3:]-shift[::-1],axis=1),.9) if len(a) else ''))
        # Annotation joins occur after image scores have been saved.
        for k,(x,h,X,H,cl) in enumerate(gt(r)):
            x,h,X,H=np.rint(np.array([x,h,X,H])-np.tile(shift,2)).astype(int).clip(0,640)
            mask=(t[h:H,x:X]>=128)!=(y[h:H,x:X]>=128)
            boxqa.append(dict(id=r['id'],box=k,area=mask.size,type=cl,changed_proxy=mask.sum(),unchanged_fraction=1-mask.mean()))
    write(R/(role+'_registration.csv'),qa);write(R/(role+'_cost.csv'),cost);write(R/(role+'_box_quality.csv'),boxqa)
if __name__=='__main__':
    scan(sys.argv[1],json.loads((R/'locked.json').read_text())['methods'] if sys.argv[1]=='test' else None)
