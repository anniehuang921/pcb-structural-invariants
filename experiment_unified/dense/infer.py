from stage1 import *
def pair(r):
 a=[]
 for k in ['template','query']:
    u,_=decode(D/r[k]);assert sha(u.tobytes())==r[k+'_hash'];a.append(u)
 return p0(*a)[:2]
def infer(role,job='s1'):
 if job=='s1':ms=load();nn=names
 else:
    from stage2 import multi,setup
    ms,nn=setup()
 folder=R/job/role;folder.mkdir(exist_ok=True,parents=True);times=[];start=now()
 for ii,row in enumerate(r for r in read('inference.csv') if r['role']==role):
    i=row['id'];t=dict(id=i);tick=now();x,y=pair(row);t['decode']=now()-tick
    buf=list(maps(x,y,ms,t,True)) if job=='s1' else multi(x,y,ms,t)
    out={}
    if job=='s1':
        t['delta']=abs(buf[2]-buf[3]).max();assert t['delta']<=1e-8
    for n,a in zip(nn,buf,strict=True):
        tic=now();idx=nms(a);t[n+'nms']=now()-tic
        t[n+'ms']=(t['decode']+t[n]+t[n+'nms'])*1e3
        out[n+'i']=idx;out[n+'s']=a.ravel()[idx];out[n+'g']=a[5::11,5::11].ravel()
        np.save(H/f'{n}_{i}.npy',a)
    if job=='s1':
        t['identical_nms']=np.array_equal(out['A1i'],out['A2i'])
        t['top5_same']=np.array_equal(out['A1i'][:5],out['A2i'][:5])
        for n,a in zip(names[2:],buf[2:]):
            z=np.round(a,10);j=nms(z);out[n+'qi']=j;out[n+'qs']=z.ravel()[j]
    np.savez(folder/(i+'.npz'),**out);times.append(t)
    if ii%50==0:print(ii,now()-start,flush=True)
 write(folder/'timing.csv',times);print('peakMiB',resource.getrusage(0).ru_maxrss/2**20)
if __name__=='__main__':infer(*sys.argv[1:])
