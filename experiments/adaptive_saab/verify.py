from baseline import *
import platform
def main():
    names=json.loads((R/'pred/names.json').read_text());diff=[]
    for row in manifest:
        if row['role']=='fit':continue
        with np.load(R/'pred'/(row['id']+'.npz')) as d:
            for k,n in [('M2b','M2_pixel'),('M2c','multi_pixelsbase')]:
                a,b=[d['s'][names.index(m)] for m in (k,n)]
                err=np.max(abs(a-b));assert err<1e-6
                diff.append(dict(id=row['id'],pair=k,max_score_error=err))
    save('pixel_gate_equivalence',diff)
    import PIL,reportlab
    (R/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pillow=PIL.__version__,reportlab=reportlab.Version,seed_data=20261209,seed_bootstraps=[17,91,601,151],cpu='Apple M6',blas_threads_requested=1),indent=2))
if __name__=='__main__':main()
