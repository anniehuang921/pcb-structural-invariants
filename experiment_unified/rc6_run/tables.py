from verify import *
from collections import Counter
def mean(rows,k):
 return np.mean([float(r[k]) for r in rows if r[k]!='']) if all(r[k]!='' for r in rows) else float('nan')
rows=read(R/'all.csv')
summary=[]
for op in ['curve','normal','valGT','top1','top3','top5']:
 for g in 'abc':
    sub=[r for r in rows if r['method'][0]==g and r['op']==op]
    summary.append(dict(model='A6'+g,op=op,**{k:mean(sub,k) for k in ['tp','fp','recall','precision','fpi']},min_tp=min(int(r['tp']) for r in sub),max_tp=max(int(r['tp']) for r in sub)))
write(R/'overview.csv',summary)
for r in summary:print(r['model'],r['op'],*[round(r[k],4) for k in ['tp','fp','recall','precision','fpi']],r['min_tp'],r['max_tp'])
for r in read(R/'bootstrap.csv')[:12]:print(*r.values())
t=read(R/'strata.csv')
for v in t:
 if v['method']=='a' and v['op']=='curve':
    print(v['value'],v['den'],*[round(mean([u for u in t if u['method'][0]==g and u['op']==v['op'] and u['key']==v['key'] and u['value']==v['value']],'tp'),2) for g in 'abc'])
