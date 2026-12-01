import csv,json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5';OUT=ROOT/'classification_copy_review'
index=json.loads((OUT/'VISUAL_REVIEW_INDEX.json').read_text())
with open(OUT/'VISUALLY_VERIFIED_FIRST_BATCH.csv',encoding='utf-8-sig',newline='') as f:verified=list(csv.DictReader(f))
byold={r['previous_path']:r for r in verified}
choices={'car':[253,240,344,125,250,259,120,2621], 'truck':[168,177,184,187,72,75,86,87], 'bus':[219,229,2556,232,233,419,420,432], 'motorcycle':[267,268,273,279,281,468,469,479], 'bicycle':[394,399,404,207,204,205]}
overview=Image.new('RGB',(1200,1050),'white');od=ImageDraw.Draw(overview);rows=[]
for ci,(cls,ids) in enumerate(choices.items()):
 canvas=Image.new('RGB',(1200,500),'white');cd=ImageDraw.Draw(canvas);cd.text((10,8),cls.upper(),fill='black')
 candidates=[byold[index[i]['path']] for i in ids if index[i]['path'] in byold and byold[index[i]['path']]['class_name']==cls]
 for j,r in enumerate(candidates):
  x=(j%4)*300;y=(j//4)*235+30
  with Image.open(ROOT/r['path']) as im:
   canvas.paste(ImageOps.contain(im.convert('RGB'),(285,195)),(x,y))
   if j<5:
    ox=j*240;oy=ci*210+25;overview.paste(ImageOps.contain(im.convert('RGB'),(230,160)),(ox,oy));od.text((ox,oy+162),f"{r['source']} / {r['split']}",fill='black')
  cd.text((x,y+197),f"{r['source']} / {r['split']}",fill='black');rows.append(dict(r,example_class=cls,example_position=j))
 od.text((5,ci*210+5),cls.upper(),fill='black');canvas.save(OUT/f'class_examples_{cls}.jpg',quality=94)
overview.save(OUT/'CLASS_EXAMPLES_OVERVIEW.jpg',quality=94)
with open(OUT/'CLASS_EXAMPLES_INDEX.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Saved real class examples',len(rows))
