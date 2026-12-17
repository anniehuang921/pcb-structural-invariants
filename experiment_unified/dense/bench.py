"""Isolated, standalone process. Fixed stratified timing subset; no label IO."""
from infer import *
from stage2 import ssim
from overlap import compile_model
def benchmark(n):
    which=[7,11,13] if n in ['A3','A4'] else [int(n[1:])] if n.startswith('S') else [11] if n not in ['A0','A0m','A5'] else []
    files=[M/(('pixel' if n=='A1' else 'saab')+str(s)+'.npz') for s in which]
    models=[dict(np.load(f)) for f in files];cal=[json.loads((R/f'p95_{s}.json').read_text()) if n.startswith('S') or n in ['A3','A4'] else [1,1] for s in which]
    if n.startswith('O'):B,c,K=compile_model()
    def one(x,y):
        a=b=inv=0;arr=[];start=now()
        if n=='A0':z=abs(y-x)[roi]
        elif n=='A0m':
            z=np.empty((616,616),'f');u=abs(y-x);L.med(V(u),V(z))
        elif n=='A5':z=ssim(x,y)
        elif n=='O1':z=abs(np.fft.irfft2(np.fft.rfft2(y.astype(float))*K)[22:638,22:638]-c.mean())
        else:
            for s,m,h in zip(which,models,cal):
                st=int(n[1:]) if n.startswith('O') else 4
                tic=now();t=blocks(y,s,st);a+=now()-tic
                tic=now();r=t-(t@B+c if n.startswith('O') else predict(t,m));b+=now()-tic
                tic=now();arr.append(back(r,s,st,3 if n=='A4' else 0)/h[int(n=='A4')]);inv+=now()-tic
            z=sum(arr)/len(arr)
        tic=now();q=nms(z);post=now()-tic
        return dict(score=1000*(tic-start),patch=1000*a,predict=1000*b,back=1000*inv,nms=1000*post)
    allow=whitelist('fit')
    for rec in list(allow.values())[:5]:
        x=template(D,rec,allow).astype('f')/255;one(x,np.roll(x,1,0))
    rows=[];data=read('inference.csv')
    for g in ['group12100','group12300','group90100']:
        for r in [i for i in data if i['group']==g and i['role']=='test'][:8]:
            st=now();x,y=pair(r);de=now()-st;tim=one(x,y)
            rows.append(dict(method=n,id=r['id'],total=1000*(now()-st),decode_verify=de*1000,**tim))
    write(R/f'time_{n}.csv',rows)
    return dict(method=n,model_files_bytes=sum(f.stat().st_size for f in files),peak_MiB=resource.getrusage(0).ru_maxrss/2**20,p50_ms=np.median([r['total'] for r in rows]),p95_ms=np.percentile([r['total'] for r in rows],95))
if __name__=='__main__':
 import subprocess
 if len(sys.argv)>1:print(json.dumps(benchmark(sys.argv[1])))
 else:
    cc=[json.loads(subprocess.check_output([sys.executable,'bench.py',n])) for n in names+['O11','O5','O4','O2','O1','S7','S11','S13','A3','A4','A5']]
    write(R/'cpu.csv',cc)
