from predict import *
from infer import pair
def bench(n):
 path=M/(n+'.npz');m=dict(np.load(path))
 allow=whitelist('fit')
 for r in list(allow.values())[:5]:nms(score(template(D,r,allow).astype('f')/255,m)[roi])
 rows=[];data=read('../dense/inference.csv')
 for g in ['group12100','group12300','group90100']:
    for r in [i for i in data if i['group']==g and i['role']=='test'][:8]:
        st=now();x,y=pair(r);t=now();v=score(y,m)[roi];u=now();ix=nms(v);end=now()
        rows.append(dict(id=r['id'],total=(end-st)*1000,decode=(t-st)*1000,score=(u-t)*1000,nms=(end-u)*1000))
 write(R/('bench_'+n+'.csv'),rows)
 return dict(model=n,bytes=path.stat().st_size,peak_MiB=resource.getrusage(0).ru_maxrss/2**20,p50=np.median([r['total'] for r in rows]),p95=np.percentile([r['total'] for r in rows],95))
if __name__=='__main__':
 import subprocess
 if len(sys.argv)>1:print(json.dumps(bench(sys.argv[1])))
 else:write(R/'cpu.csv',[json.loads(subprocess.check_output([sys.executable,'bench6.py',n])) for n in 'a b0 b1 b2 c0 c1 c2'.split()])
