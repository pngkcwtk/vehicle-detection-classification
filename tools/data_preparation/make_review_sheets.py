import argparse,csv,json,random
from PIL import Image,ImageOps,ImageDraw
from refine_notsure_review import ROOT,REC,load
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--mode',default='reference_conflicts');ap.add_argument('--count',type=int,default=288);a=ap.parse_args()
paths,f,_,_,ann=load();gold={r['path']:r for r in ann};index={p:i for i,p in enumerate(paths)}
with open(REC/'mobileclip_predictions.csv',encoding='utf-8-sig',newline='') as h:raw={r['path']:r for r in csv.DictReader(h)}
if a.mode=='reference_conflicts':
 mobile=np.asarray(np.load(REC/'mobileclip_features.npy'),dtype=np.float32)
 ctx=json.loads((REC/'context_annotations.json').read_text());carrefs=[index[r['path']] for r in ctx if r['visual_label']=='car' and 'dual-embedding' in r['basis']]
 selected=[]
 for p,r in gold.items():
  if r['visual_label']!='truck' or p not in index:continue
  j=index[p];s=(np.asarray(f[j],dtype=np.float32)@np.asarray(f[carrefs],dtype=np.float32).T/2+mobile[j]@mobile[carrefs].T)/2
  selected.append(dict(r,similarity=float(s.max())))
 selected=sorted(selected,key=lambda r:-r['similarity'])[:a.count]
else:
 with open(REC/'candidate_decisions.csv',encoding='utf-8-sig',newline='') as h:rows=list(csv.DictReader(h))
 selected=[r for r in rows if r['action']=='keep_uncertain' and r['path'] not in gold];random.Random(1720).shuffle(selected);selected=selected[:a.count]
with open(REC/f'{a.mode}_index.json','w') as h:json.dump(selected,h,indent=2)
for start in range(0,len(selected),48):
 sheet=Image.new('RGB',(1200,1200),'white');d=ImageDraw.Draw(sheet)
 for k,r in enumerate(selected[start:start+48]):
  with Image.open(ROOT/r['path']) as im:im=ImageOps.contain(im.convert('RGB'),(194,115))
  x=k%6*200;z=k//6*150;sheet.paste(im,(x+(194-im.width)//2,z));d.text((x+2,z+117),f"{start+k:03d} {r.get('visual_label',r.get('new_class',''))} {r['path'].split('/')[0]}",fill='black');d.text((x+2,z+133),f"raw {raw[r['path']]['proposed_class']} {float(raw[r['path']]['class_probability']):.2f}",fill='black')
 sheet.save(REC/f'{a.mode}_{start//48:02d}.jpg',quality=95)
