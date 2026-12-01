import csv,json,hashlib
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5';READY=ROOT/'classification_ready';OUT=ROOT/'classification_copy_review'
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
reviewed=read(READY/'visually_reviewed_subset.csv');byold={r['previous_path']:r for r in reviewed};index=json.loads((OUT/'VISUAL_REVIEW_INDEX.json').read_text())
choices={'car':[253,240,259,262],'truck':[294,300,307,299],'bus':[219,229,232,233],'motorcycle':[267,268,273,279],'bicycle':[394,399,404]}
coco={}
for cls,ids in choices.items():
 picks=[byold[index[i]['path']] for i in ids if index[i]['path'] in byold and byold[index[i]['path']]['source']=='coco' and byold[index[i]['path']]['class_name']==cls]
 seen={r['path'] for r in picks}
 pool=sorted([r for r in reviewed if r['source']=='coco' and r['class_name']==cls],key=lambda r:int(r['width'])*int(r['height']),reverse=True)
 for r in pool:
  if len(picks)>=4:break
  if r['path'] not in seen:picks.append(r);seen.add(r['path'])
 coco[cls]=picks
current={r['content_sha256']:r for r in reviewed};aic={c:[] for c in ['car','truck','bus','motorcycle']}
for r in read(OUT/'AIC21_CLASS_EXAMPLES_INDEX.csv'):
 m=current[r['content_sha256']];assert m['source']=='aic21';aic[m['class_name']].append(m)
font=lambda n,b=False:ImageFont.truetype('C:/Windows/Fonts/'+('arialbd.ttf' if b else 'arial.ttf'),n)
records=[]
for source,groups in [('coco',coco),('aic21',aic)]:
 canvas=Image.new('RGB',(1440,95+len(groups)*265+25),'#f1f5f9');d=ImageDraw.Draw(canvas)
 d.text((24,14),source.upper()+' | Vehicle class examples',font=font(30,True),fill='#0f172a')
 subtitle='Real reviewed crops | pickup = truck | minivan = car'
 if source=='aic21':subtitle+=' | No confirmed bicycle examples'
 d.text((24,55),subtitle,font=font(17),fill='#475569')
 for ci,(cls,rr) in enumerate(groups.items()):
  y=95+ci*265;d.text((24,y+3),cls.upper(),font=font(23,True),fill='#0f172a')
  for j,r in enumerate(rr[:4]):
   assert r['source']==source and r['class_name']==cls
   p=READY/r['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['content_sha256']
   x=20+j*355;iy=y+38;d.rounded_rectangle((x,iy,x+342,iy+208),radius=8,fill='white')
   with Image.open(p) as im:
    thumb=ImageOps.contain(im.convert('RGB'),(330,165));canvas.paste(thumb,(x+6+(330-thumb.width)//2,iy+4+(165-thumb.height)//2))
   suffix=Path(r['source_video']).stem if source=='aic21' else 'COCO crop'
   d.text((x+8,iy+174),r['split']+' | '+suffix,font=font(16),fill='#334155')
   records.append({'source':source,'class_name':cls,'column':j+1,'split':r['split'],'path':r['path'],'content_sha256':r['content_sha256']})
 canvas.save(OUT/('SOURCE_EXAMPLES_'+source.upper()+'.jpg'),quality=95)
with open(OUT/'SOURCE_EXAMPLES_INDEX.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print('Saved separate COCO and AIC21 class sheets:',len(records),'real reviewed crops')
