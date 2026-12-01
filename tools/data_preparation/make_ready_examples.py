import csv,json,hashlib,collections
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5'
OUT=ROOT/'classification_copy_review';READY=ROOT/'classification_ready'
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rows=read(READY/'manifest.csv');by_path={r['path']:r for r in rows}
reviewed=read(READY/'visually_reviewed_subset.csv');byold={r['previous_path']:r for r in reviewed}
index=json.loads((OUT/'VISUAL_REVIEW_INDEX.json').read_text())
choices={'car':[253,240,344,125], 'truck':[177,184,72,87], 'bus':[219,229,2556,232], 'motorcycle':[267,268,273,279], 'bicycle':[394,399,404,207]}
groups={cls:[byold[index[i]['path']] for i in ids] for cls,ids in choices.items()}
aic=collections.defaultdict(list)
for r in read(OUT/'AIC21_CLASS_EXAMPLES_INDEX.csv'):
 p=r['path'].removeprefix('classification_ready/');aic[r['class_name']].append(by_path[p])
fontpath=Path('C:/Windows/Fonts/arial.ttf');boldpath=Path('C:/Windows/Fonts/arialbd.ttf')
def font(size,bold=False):return ImageFont.truetype(str(boldpath if bold else fontpath),size)
records=[]
def build(groups,name,title,subtitle):
 width=1440;rowheight=265;top=95
 canvas=Image.new('RGB',(width,top+len(groups)*rowheight+25),'#f1f5f9');d=ImageDraw.Draw(canvas)
 d.text((25,14),title,font=font(29,True),fill='#0f172a');d.text((25,54),subtitle,font=font(18),fill='#475569')
 for ci,(cls,rr) in enumerate(groups.items()):
  y=top+ci*rowheight
  d.text((25,y+4),cls.upper(),font=font(23,True),fill='#0f172a')
  for j,r in enumerate(rr[:4]):
   p=READY/r['path'];assert by_path[r['path']]['class_name']==cls
   assert hashlib.sha256(p.read_bytes()).hexdigest()==r['content_sha256']
   x=20+j*355;iy=y+38
   d.rounded_rectangle((x,iy,x+342,iy+208),radius=8,fill='white')
   with Image.open(p) as im:
    thumb=ImageOps.contain(im.convert('RGB'),(330,165));canvas.paste(thumb,(x+6+(330-thumb.width)//2,iy+4+(165-thumb.height)//2))
   source='AIC21' if r['source']=='aic21' else 'COCO'
   detail=Path(r['source_video']).stem if r['source_video'] else 'original crop'
   d.text((x+8,iy+174),f"{source} | {r['split']} | {detail}",font=font(16),fill='#334155')
   records.append({'sheet':name,'row_class':cls,'column':j+1,'path':r['path'],'split':r['split'],'source':r['source'],'class_name':r['class_name'],'sha256':r['content_sha256']})
 canvas.save(OUT/name,quality=95)
build(groups,'READY_CLASS_EXAMPLES.jpg','Classification-ready dataset: class examples','Real reviewed crops | pickup = truck | minivan = car')
build(aic,'READY_AIC21_CLASS_EXAMPLES.jpg','AIC21: examples from the ready dataset','Real reviewed crops | grouped by source clip | no confirmed AIC21 bicycle examples')
with open(OUT/'READY_EXAMPLES_INDEX.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print('Examples saved; selected image hashes verified:',len(records))
