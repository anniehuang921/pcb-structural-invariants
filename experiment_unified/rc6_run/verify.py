from predict import *
from evaluate import match,edges
names='a b0 b1 b2 c0 c1 c2'.split()
def verify():
 assert count(3,1).min()==count(3,1).max()==9
 q=np.zeros((25,25));q[0,:13]=1;assert list(nms(q,.1))==[0,12] and not len(nms(q,2))
 assert match([0,1],{0:[0,1],1:[0]})=={0:1,1:0}
 assert len(set(C)&set(O))==0 and len(O)==112
 out=[];allow=whitelist('fit')
 for rec in list(allow.values())[:5]:
    x=template(D,rec,allow).astype('f')/255
    for n in names:
        m=dict(np.load(M/(n+'.npz')))
        a=score(x,m,15);b=score(x,m,16);diff=abs(a-b).max();assert diff<1e-8
        for i,j in [(12,12),(627,627),(256,379)]:
            residual=[]
            for t in range(-1,2):
                for u in range(-1,2):
                    p=x[i+t-5:i+t+6,j+u-5:j+u+6].reshape(-1).astype(float)
                    v=p[O]-m['mu']
                    if 'U' in m:v=v@m['U'].T
                    v=v@m['w']+m['b']
                    if 'w2' in m:v=np.maximum(v,0)@m['w2']+m['b2']
                    residual.append(x[i,j]-v[(1-t)*3+1-u])
            err=abs(abs(np.mean(residual))-a[i,j]);assert err<1e-8
            out.append(dict(id=rec['id'],method=n,x=j,y=i,batch_error=diff,direct_error=err))
 write(R/'checks.csv',out)
if __name__=='__main__':verify()
