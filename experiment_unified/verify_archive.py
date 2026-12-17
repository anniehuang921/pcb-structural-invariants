"""Read-only archive consistency audit. No PCB images, no BLAS, no training."""
import csv, hashlib, json, math
from pathlib import Path
from collections import Counter, defaultdict

root=Path(__file__).resolve().parent
def read(path):
    with (root/path).open(newline='') as f:
        return list(csv.DictReader(f))
def digest(path):
    return hashlib.sha256((root/path).read_bytes()).hexdigest()
if not __debug__: raise RuntimeError("Do not use -O")
assert digest('protocol/manifest.csv')==json.loads((root/'protocol/config.yaml').read_text())['manifest']
rows=read('protocol/manifest.csv')
assert len(rows)==len(set(r['id'] for r in rows))==1500
roles=['fit','validation','test']
ids={role:{r['id'] for r in rows if r['role']==role} for role in roles}
assert list(map(len,ids.values()))==[938,227,234]
for key in ['group','hash']:
    sets=[{r[k] for r in rows if r['role']==role for k in (['group'] if key=='group' else ['template_hash','query_hash'])} for role in roles]
    assert sum(map(len,sets))==len(set.union(*sets))
a,b=[{r['id'] for r in read('protocol/'+k+'_only.csv')} for k in ['fit','cal']]
assert len(a)==750 and len(b)==188 and not a&b and a|b==ids['fit']
for r in read('rc6_run/results/train.csv'):
    assert digest('rc6_run/models/'+r['model']+'.npz')==r['hash']
scores={}; totals=0
for folder in ['dense/results/'+j for j in ('s1','s2','o')]+['rc6_run/results/'+j for j in 'a b0 b1 b2 c0 c1 c2'.split()]+['rc7_fusion/results/f']:
    lock=json.loads((root/folder/'lock.json').read_text())
    for role,G in [('validation',1218),('test',1467)]:
        base=folder+'/'+role+'/'
        cases=defaultdict(list)
        for r in read(base+'cases.csv'):cases[r['method'],r['op']].append(r)
        for m in read(base+'metrics.csv'):
            name,op=m['method'],m['op']
            batch=cases.pop((name,op))
            assert len(batch)==len(ids[role]) and {r['id'] for r in batch}==ids[role]
            tp,fp,gt=[sum(int(r[k]) for r in batch) for k in ['tp','fp','gt']]
            assert (tp,fp,gt)==(int(m['tp']),int(m['fp']),G)
            assert math.isclose(float(m['recall']),tp/G) and math.isclose(float(m['fpi']),fp/len(batch))
            if op=='valGT' or (role=='validation' and op=='curve'):assert float(m['threshold'])==lock[name]
            if op=='curve':assert 2*fp<=len(batch)
            if role=='test':
                key=name,op
                assert scores.setdefault(key,(tp,fp))==(tp,fp)
            totals+=1
        assert not cases
for r in read('rc7_fusion/results/comparison.csv'):
    m=r['method'];names={'A6a':['a'],'A6b':['b0','b1','b2'],'A6c':['c0','c1','c2']}.get(m,[m])
    for j,k in enumerate(['tp','fp']):
        assert math.isclose(float(r[k]),sum(scores[n,r['op']][j] for n in names)/len(names))
curves={(r['method'],float(r['budget'])):float(r['tp']) for r in read('rc7_fusion/results/curves.csv')}
for r in read('rc7_fusion/results/budgets.csv'):
    for k,v in r.items():
        if k.startswith('fp'):assert curves[r['method'],float(k[2:])]==float(v)
r=read('dense/results/s2/test/gt.csv')
def hits(n):return {(x['id'],x['box']) for x in r if x['method']==n and x['op']=='curve' and x['hit']=='1'}
p,w=hits('A3'),hits('A4')
assert (len(p-w),len(p&w),len(w-p),1467-len(p|w))==(393,303,57,714)
assert scores['S13','valGT']==(396,39) and scores['S13','curve']==(724,117)
print('PASS: split, model hashes,',totals,'rollups, validation locks, cross-release counts, budget grid, A3/A4 overlap')
