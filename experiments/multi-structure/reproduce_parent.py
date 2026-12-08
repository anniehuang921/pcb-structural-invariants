"""Repeat named baseline outputs without modifying either baseline or archived results."""
import csv,json,subprocess,sys,tempfile
from pathlib import Path
from run import PARENT,OUT
def check():
    root=PARENT.parent.parent
    with tempfile.TemporaryDirectory() as tmp:
        copy=Path(tmp)
        files=subprocess.check_output(['git','ls-tree','-r','--name-only','c3a9eae','experiments/finite-field','experiments/deeppcb-recheck/source_bundle/prior'],cwd=root).decode().splitlines()
        wanted=[f for f in files if f.endswith('.py') or Path(f).name in ('official_test.txt','official_trainval.txt','sample.json')]
        for f in wanted:
            target=copy/f;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(subprocess.check_output(['git','show','c3a9eae:'+f],cwd=root))
        base=copy/'experiments/finite-field'
        for prog in ('synthetic.py','pcb.py','audit.py'):
            subprocess.run([sys.executable,prog,sys.argv[1]],cwd=base,check=True)
        out={}
        for f,skip in [('e1.csv',['enumeration_s']),('e3.csv',['cpu_wall_ms']),('manifest.csv',[]),('dictionary_audit.csv',[]),('cutoffs.csv',[]),('registration_quality.csv',[])]:
            def load(p):return [{k:v for k,v in r.items() if k not in skip} for r in csv.DictReader((p/'results'/f).open())]
            pinned=load(PARENT);assert pinned==load(base),f
            out[f]=len(pinned)
        (OUT/'reproduction.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':check()
