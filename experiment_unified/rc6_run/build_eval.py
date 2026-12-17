from pathlib import Path
s=Path('../dense/assess.py').read_text()
s=s[:s.index(" if job=='s1'")]+""" methods=[job];normal={job:float((R/(job+'tau.txt')).read_text())}
"""+s[s.index(" folder=R/job;dst"):];s=s.replace('for n in methods+[m+\'_grid\' for m in methods if job!="o" and not m.endswith("q")]:','for n in methods:')
Path('evaluate6.py').write_text(s)
s=Path('../dense/summarize.py').read_text().replace('from assess import *','from evaluate6 import *')
s=s[:s.index(' for n,m in [(')]+''' for op in ['curve','normal','valGT']:
    for unit in ['image','group']:
        for k in 'bc':vals[k,op,unit]=np.mean([vals[k+str(i),op,unit] for i in range(3)],axis=0)
 for n,m in [('b','a'),('c','b')]+[(k+str(i),'a' if k=='b' else 'b'+str(i)) for i in range(3) for k in 'bc']:
'''+s[s.index("    for op in ['curve','normal','valGT']:",s.index(' for n,m in [(')):]
s=s[:s.index("if __name__")]+"if __name__=='__main__':sumrun([(n,[n]) for n in 'a b0 b1 b2 c0 c1 c2'.split()])\n"
Path('summary6.py').write_text(s)
