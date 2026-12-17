from verify import *
from collections import Counter
out=[]
for n in ['A2']+names:
 for op in ['curve','normal','valGT']:
    z=[r for r in read(('../dense/results/s1' if n=='A2' else 'results/'+n)+'/test/gt.csv') if r['op']==op and r['method']==n and int(r['hit'])]
    a={(r['id'],r['box']) for r in z}
    if n=='A2':globals()[op]=a;continue
    b=globals()[op]
    out.append(dict(model=n,op=op,common=len(a&b),only_A6=len(a-b),only_A2=len(b-a)))
write(R/'vs_A2.csv',out)
v=read(R/'diagnostics.csv')
for n in names:
 q=[r for r in v if r['model']==n and r['op']=='curve']
 print(n,Counter(r['status'] for r in q),np.percentile([float(r['peak']) for r in q],[25,50,75]))
