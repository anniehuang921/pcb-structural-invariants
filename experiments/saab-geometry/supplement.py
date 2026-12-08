"""Exploratory additive utility check, executed after the prespecified comparison."""
import json
import numpy as np
from run_saab import OUT,read,pcb,blocks,save
from model import projected
from evaluate import evaluate
m=np.load(OUT/'model.npz');W=m['W'];b=m['b'];sd=m['sd']
rr=read(OUT/'manifest.csv');fit=[]
for r in rr:
    if r['role']!='fit':continue
    t,y=pcb.inputs(r);_,v=pcb.registration(t,y)
    z=(blocks(v['subpixel'][0])-blocks(t))@W.T
    fit.append(np.column_stack([(z**2).mean(1)**.5,((z/sd)**2).mean(1)**.5,(projected(z,m['geometry'])/m['geometry_scale']).max(1)]))
scale=np.mean(np.concatenate(fit)**2,axis=0)**.5
names=json.loads((OUT/'methods.json').read_text());f=np.load(OUT/'scores.npz');data={}
for u in f.files:
    a=f[u];values=a[:,[names.index(j) for j in ('A1','A2','C4')]]/scale
    new=[np.maximum(values[:,j],values[:,2]) for j in range(2)]
    data[u]=np.column_stack([a[:,:names.index('A1_plus_C4')] if 'A1_plus_C4' in names else a,*new])
f.close()
if 'A1_plus_C4' not in names:names+=['A1_plus_C4','A2_plus_C4']
np.savez_compressed(OUT/'scores.npz',**data)
(OUT/'methods.json').write_text(json.dumps(names))
evaluate()
