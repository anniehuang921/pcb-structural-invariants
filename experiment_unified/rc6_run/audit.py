from core import *
from evaluate import match
rows=read('../protocol/manifest.csv');assert sha(Path('../protocol/manifest.csv').read_bytes())==cfg['manifest']
a,b=whitelist('fit'),whitelist('cal')
assert len(a)==750 and len(b)==188 and not set(a)&set(b)
groups=[]; hashes=[]
for role in ['fit','validation','test']:
 q=[r for r in rows if r['role']==role];groups.append(set(r['group'] for r in q));hashes.append(set(r[k+'_hash'] for r in q for k in ['template','query']))
 if role=='fit':assert set(a)|set(b)=={r['id'] for r in q}
 print(role,len(q),sorted(groups[-1]))
for h in [groups,hashes]:
 for i in range(3):
    for j in range(i):assert h[i].isdisjoint(h[j])
for r in read('../dense/results/all.csv'):
 n,op=r['method'],r['op']
 if n not in ['A0','A1','A2','A3','A4','A5']:continue
 f='s1' if n in ['A0','A1','A2'] else 's2'
 z=[v for v in read('../dense/results/'+f+'/test/cases.csv') if v['method']==n and v['op']==op]
 assert len(z)==234 and all(sum(int(v[k]) for v in z)==int(r[k]) for k in ['tp','fp'])
print('RC2 per-image rollup ok')
assert len(match([0,1],{0:[0],1:[0]}))==1 and not match([],{})
check()
write('coords.csv',[{k:r[k] for k in ['id','x','y']} for r in read('../dense/results/corruption.csv')])
write('inputs.csv',[{k:r[k] for k in ['id','query','query_hash','role']} for r in rows if r['role'] in ['test','validation']])
