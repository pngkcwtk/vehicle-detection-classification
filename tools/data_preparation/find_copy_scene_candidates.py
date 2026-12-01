import csv,json,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5'
OUT=ROOT/'classification_copy_review'
index=json.loads((OUT/'VISUAL_REVIEW_INDEX.json').read_text())
labels=json.loads((OUT/'visual_labels.json').read_text())
def feature(path):
 with Image.open(ROOT/path) as im:
  ratio=im.width/im.height
  a=np.asarray(im.convert('RGB').resize((24,24)),dtype=np.float32)/255
 return a,ratio
refs=[]
for i,r in enumerate(index):
 code=labels.get(str(i))
 if ('aic_cam_5_' in r['path'] and code=='X') or ('aic_cam_19_' in r['path'] and code in ['X','C']):
  a,ratio=feature(r['path']);refs.append((i,r['path'],code,a,ratio))
seen={r['path'] for r in index}
with open(OUT/'IMAGE_AUDIT.csv',encoding='utf-8-sig',newline='') as f:
 rows=[r for r in csv.DictReader(f) if r['path'] not in seen and re.search(r'aic_cam_(5|19)_',r['path'])]
def match(r):
 a,ratio=feature(r['path']);best=None
 cam='aic_cam_5_' if 'aic_cam_5_' in r['path'] else 'aic_cam_19_'
 for i,path,code,b,br in refs:
  if cam not in path or abs(np.log(ratio/br))>.12:continue
  mae=float(np.abs(a-b).mean())
  if mae<.075 and (best is None or mae<best['mae']):best=dict(r,reference_index=i,reference_path=path,reference_code=code,mae=mae)
 return best
matches=[]
with ThreadPoolExecutor(max_workers=12) as pool:
 for r in pool.map(match,rows):
  if r:matches.append(r)
matches.sort(key=lambda r:(r['reference_code'],r['mae']))
(OUT/'SCENE_CANDIDATES.json').write_text(json.dumps(matches,indent=2))
for start in range(0,len(matches),48):
 canvas=Image.new('RGB',(1200,1200),'white');d=ImageDraw.Draw(canvas)
 for j,r in enumerate(matches[start:start+48]):
  x=(j%6)*200;y=(j//6)*150
  with Image.open(ROOT/r['path']) as im:canvas.paste(ImageOps.contain(im.convert('RGB'),(190,112)),(x,y))
  d.text((x,y+113),f"S{start+j} {r['class_name']} ->{r['reference_code']} {r['mae']:.3f}",fill='black')
  d.text((x,y+127),Path(r['path']).name[-27:],fill='black')
 canvas.save(OUT/f'scene_{start//48:03d}.jpg')
print('Scene candidate pool',len(rows),'references',len(refs),'matches',len(matches),flush=True)
