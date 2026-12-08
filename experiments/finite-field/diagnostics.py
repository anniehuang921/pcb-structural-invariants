"""Post-protocol diagnostics; never changes the main detector."""
import csv
from collections import Counter
import json
import numpy as np
from PIL import Image
import pcb
from field import checks, key
from registration import registration, warp
from synthetic import emit


def slopes(patches,k):
    w=patches.shape[-1]
    sheared=np.stack([np.roll(patches[:,r,:],k*r,axis=1) for r in range(w)],axis=1)
    return checks(sheared)


def main():
    rows=list(csv.DictReader((pcb.OUT/'manifest.csv').open()))
    stats=[]; learned=[]; loss=[]; banks={}
    for row in rows:
        x,y=pcb.inputs(row)
        _,variants=registration(x,y)
        if row['role'] in ('fit','normal'):
            blocks=pcb.tiles(variants['subpixel'][0].astype(int)-x,11)
            for k in (0,1,2,-1):
                banks.setdefault((row['role'],k),Counter()).update(map(key,slopes(blocks,k)))
        if row['role'] not in ('normal','test'):continue
        for pol,(q,meta) in variants.items():
            dy,dx=meta['dy'],meta['dx']
            f=warp(y,dy,dx)
            # Compare two explicitly integer encodings. A real-valued field syndrome is undefined.
            blocks=pcb.tiles(f-x,11)
            rounded_late=np.rint(np.concatenate([blocks.sum(-1),blocks.sum(-2)],-1)).astype(int)%257
            rounded_first=checks(pcb.tiles(q.astype(int)-x,11))
            stats.append(dict(id=row['id'],role=row['role'],policy=pol,
                changed_by_round_order=float(np.any(rounded_first!=rounded_late,axis=1).mean()),
                **meta))
            if row['role']=='test' and meta['accepted']:
                boxes=np.loadtxt(pcb.ROOT/'PCBData'/row['annotation'],dtype=int,ndmin=2)
                pcb.overlay(x,q,[],[(a-dx,b-dy,c-dx,d-dy,cl) for a,b,c,d,cl in boxes],
                            pcb.OUT/('accepted_'+row['id']+'_'+pol+'.png'))
                pcb.overlay(x,y,[],boxes,pcb.OUT/('accepted_'+row['id']+'_before.png'))
        if row['role']=='normal':
            # A known one-pixel addition/removal at a physical query coordinate.
            # Estimate each transform twice to catch defects influencing the geometry.
            cy,cx=y.shape[0]//2,y.shape[1]//2
            inj=y.copy();a=32 if int(y[cy,cx])<=223 else -32
            inj[cy,cx]=int(y[cy,cx])+a
            _,changed=registration(x,inj)
            for pol,(q,m) in variants.items():
                qi,mi=changed[pol]; delta=qi.astype(int)-q.astype(int)
                location=(round(cy-m['dy']),round(cx-m['dx']))
                i,j=location
                patch=delta[i-5:i+6,j-5:j+6]
                loss.append(dict(id=row['id'],policy=pol,peak_fraction=np.abs(patch).max()/abs(a),
                    changed_pixels=int(np.count_nonzero(patch)),syndrome_visible=int(np.any(checks(patch))),
                    same_transform=int((mi['dy'],mi['dx'])==(m['dy'],m['dx']))))
    for k in (0,1,2,-1):
        train=banks['fit',k];test=banks['normal',k]
        common={a for a,_ in train.most_common(8)}
        learned.append(dict(slope=k,fit_coverage=sum(train[a] for a in common)/sum(train.values()),
            heldout_coverage=sum(test[a] for a in common)/sum(test.values())))
    best=max(learned,key=lambda a:a['fit_coverage'])['slope']
    for item in learned:item['selected']=int(item['slope']==best)
    emit('learned_layout.csv',learned);emit('rounding.csv',stats);emit('injection_preservation.csv',loss)
    # Additional role-crossing near-duplicate diagnostic, template to template.
    thumbs=[]
    for r in rows:
        x=pcb.read(r['template'])
        thumbs.append(np.asarray(Image.fromarray(x).resize((32,32),Image.Resampling.BOX),dtype=float))
    pairs=[(np.abs(thumbs[i]-thumbs[j]).mean(),a['id'],b['id']) for i,a in enumerate(rows)
           for j,b in enumerate(rows[:i]) if a['role']!=b['role']]
    (pcb.OUT/'template_audit.json').write_text(json.dumps(dict(cross_pairs=len(pairs),
        near=sum(bool(a<2) for a,*_ in pairs),closest=min(pairs))))
if __name__=='__main__':main()
