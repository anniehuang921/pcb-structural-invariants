import csv
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
p=Path('results')
rows=list(csv.DictReader((p/'dictionary_audit.csv').open()))
fig=Image.new('RGB',(850,230),'white');d=ImageDraw.Draw(fig)
font=ImageFont.load_default(size=21);small=ImageFont.load_default(size=18)
d.text((18,10),'Why did 11 x 11 decoding miss all 164 annotated boxes?',font=font,fill='#152e40')
for j,(k,name) in enumerate([('empty','No compatible explanation'),('null_allowed','Normal variation allowed'),('physically_rejected','Outside intensity range'),('candidate','Defect candidate retained')]):
    n=sum(int(r[k]) for r in rows if r['overlaps_box']=='1');y=58+40*j
    d.text((18,y),name,font=small,fill='#283c43')
    if n:d.rectangle((280,y+1,280+n/2085*435,y+22),fill='#327d78')
    d.text((733,y),str(n),font=font,fill='#152e40')
fig.save(p/'failure_counts.png')
