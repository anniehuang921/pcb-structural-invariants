"""Translation-only, label-blind registration. Offsets sample the observed image."""
import numpy as np


def warp(image, dy, dx):
    i,j=int(np.floor(dy)),int(np.floor(dx));a,b=dy-i,dx-j
    # Edge padding; study only scores the common interior.
    pad=5
    z=np.pad(image.astype(np.float32),pad,mode="edge")
    h,w=image.shape
    def part(r,c):return z[pad+r:pad+r+h,pad+c:pad+c+w]
    f=(1-a)*((1-b)*part(i,j)+b*part(i,j+1))+a*((1-b)*part(i+1,j)+b*part(i+1,j+1))
    return f


def landmarks(t,y):
    rows=[]
    for i,cy in enumerate(range(48,t.shape[0]-24,80)):
        for j,cx in enumerate(range(48,t.shape[1]-24,80)):
            a=t[cy-12:cy+12:2,cx-12:cx+12:2].astype(float)
            if a.std()<26:continue
            costs=np.array([[np.abs(a-y[cy-12+dy:cy+12+dy:2,cx-12+dx:cx+12+dx:2]).mean()
                             for dx in range(-3,4)] for dy in range(-3,4)])
            z=min(np.ndindex(costs.shape),key=lambda k:(costs[k],abs(k[0]-3)+abs(k[1]-3),k))
            def refine(axis):
                k=z[axis]
                if k in (0,6):return 0.
                v=costs[:,z[1]] if axis==0 else costs[z[0],:]
                curvature=v[k-1]+v[k+1]-2*v[k]
                return float(np.clip((v[k-1]-v[k+1])/(2*curvature),-.5,.5)) if curvature>1e-6 else 0.
            rows.append((cy,cx,(i+j)%2,z[0]-3+refine(0),z[1]-3+refine(1)))
    return np.asarray(rows).reshape(-1,5)


def registration(t,y):
    anchors=landmarks(t,y); fit=anchors[anchors[:,2]==0]; audit=anchors[anchors[:,2]==1]
    shift=np.median(fit[:,3:],axis=0) if len(fit) else np.zeros(2)
    agree=float(np.mean(np.linalg.norm(fit[:,3:]-shift,axis=1)<=1)) if len(fit) else 0.
    def cost(im):
        vals=[]
        for cy,cx,*_ in audit:
            cy,cx=int(cy),int(cx)
            sl=np.s_[cy-10:cy+10,cx-10:cx+10]
            vals.append(np.abs(t[sl].astype(float)-im[sl]).mean())
        return float(np.median(vals)) if vals else 0.
    pre=cost(y);out={}
    for policy,d in (("raw",np.zeros(2)),("integer",np.rint(shift)),("subpixel",np.rint(shift*4)/4)):
        f=warp(y,*d); q=np.rint(f).astype(np.uint8)
        applied=bool(np.any(d) and len(fit)>=4 and len(audit)>=4 and agree>=.5 and cost(q)+.5<pre)
        if not applied:q=y;f=y;d=np.zeros(2)
        out[policy]=(q,dict(dy=float(d[0]),dx=float(d[1]),accepted=int(applied),consensus=agree,
                             audit_mae_before=pre,audit_mae_after=cost(q),anchors=len(audit),
                             round_mae=float(np.abs(f.astype(float)-q).mean()),
                             fractional_fraction=float(np.mean(np.abs(f.astype(float)-q)>1e-6))))
    return anchors,out
