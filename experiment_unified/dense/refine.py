from cal2 import *
def refine(s):
 while not (R/f'hist{s}.npy').exists():time.sleep(3)
 time.sleep(1);ins=[i for i in json.loads((R/'bins.json').read_text()) if i['s']==s]
 assert len(ins)==2
 m=load(s)[1];hs=np.load(R/f'hist{s}.npy');values=[[],[]];start=now()
 for i,(_,x,y) in enumerate(stream()):
    a=components(y,m,s)
    for j,v in enumerate(a):
        b=ins[j];t=(v*100000).astype('i')
        values[j].append(v[(t>=b['low'])&(t<=b['high'])])
    if i%500==0:print(s,i,now()-start,flush=True)
 out=[]
 for j,b in enumerate(ins):
    a=np.sort(np.concatenate(values[j]))
    assert len(a)==sum(hs[j,b['low']:b['high']+1])
    k=b['rank'];v=a[k]+(a[k+1]-a[k])*b['frac']
    out.append(max(v,1/255))
 print(out);(R/f'p95_{s}.json').write_text(json.dumps(out))
if __name__=='__main__':refine(int(sys.argv[1]))
