from pathlib import Path
import subprocess,sys
for i in [1,2,5]:
 Path('budget.c').write_text(Path('../dense/boot.c').read_text().replace('2*fp>m',f'fp>{i}*m'))
 subprocess.run(['cc','-O3','-shared','-fPIC','budget.c','-o','budget.so'],check=True)
 z=Path('summary7.py').read_text().replace('boot.so','budget.so').replace("assert abs(a[0]-float(tab['curve']['recall']))<1e-9","assert abs(a[0]*1467-float(next(t for t in read(R/'budgets.csv') if t['method']==n)['fp"+str(i)+".0']))<1e-7")
 z=z[:z.index(" write(R/'all.csv'")]+f""" write(R/'ci_{i}.csv',[r for r in delts if r['op']=='curve']);write(R/'groups_{i}.csv',splits)
"""+z[z.index("if __name__"):]
 subprocess.run([sys.executable,'-c',z],check=True)
