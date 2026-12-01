import json,csv,collections,re,random
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from refine_notsure_review import ROOT,REC,load

paths,features,_,_,annotations=load();index={p:i for i,p in enumerate(paths)}
gold={r['path']:r for r in annotations if r['path'] in index}
f=np.asarray(features,dtype=np.float32);m=np.asarray(np.load(REC/'mobileclip_features.npy'),dtype=np.float32)
with open(REC/'candidate_decisions.csv',encoding='utf-8-sig',newline='') as h:rows=list(csv.DictReader(h))
by_path={r['path']:r for r in rows};scopes=collections.defaultdict(list)
for i,p in enumerate(paths):scopes[(p.split('/')[0],re.search(r'aic_cam_(\d+)_',p).group(1))].append(i)
added=[]
for scope,items in scopes.items():
 refs=[i for i in items if paths[i] in gold];y=np.array([gold[paths[i]]['visual_label'] for i in refs]);positive=np.isin(y,['car','truck','bus','motorcycle','bicycle'])
 if not positive.any():continue
 for start in range(0,len(items),1024):
  ix=np.array(items[start:start+1024]);sim=f[ix]@f[refs].T/2;mob=m[ix]@m[refs].T
  for k,j in enumerate(ix):
   p=paths[j];r=by_path[p]
   if p in gold or r['action']!='keep_uncertain':continue
   score=.5*sim[k]+.5*mob[k];score[~positive]=-1
   best=int(score.argmax());label=str(y[best]);ref=refs[best]
   other=positive&(y!=label);margin=float(score[best]-score[other].max()) if other.any() else 1.
   negative=~positive;negative_score=float((.5*sim[k,negative]+.5*mob[k,negative]).max()) if negative.any() else -1.
   top=np.argsort(-score)[:3];agree=sum(y[top]==label)
   # Two independent visual embeddings, explicit opposite and ambiguous reference veto.
   if sim[k,best]>=.87 and mob[k,best]>=.88 and margin>=.035 and score[best]>=negative_score+.02 and agree==3:
    basis=f'Same-camera/same-split visually reviewed reference={paths[ref]}; original_similarity={sim[k,best]:.4f}; mobile_similarity={mob[k,best]:.4f}; opposite_class_margin={margin:.4f}; pickup=truck; minivan=car'
    r.update(action='assign',new_class=label,review_method='auto_reviewed_same_camera_dual_embeddings',review_basis=basis)
    added.append(dict(r,reference=paths[ref],original_similarity=float(sim[k,best]),mobile_similarity=float(mob[k,best]),margin=margin))
fields=list(rows[0])
with open(REC/'extended_decisions.csv','w',encoding='utf-8-sig',newline='') as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
print('ADDED',len(added),'COUNTS',dict(collections.Counter((r['action'],r['new_class']) for r in rows)),flush=True)
random.Random(17101).shuffle(added);selected=added[:120]+sorted(added[120:],key=lambda r:r['margin'])[:120]
with open(REC/'extended_audit_index.json','w') as h:json.dump(selected,h,indent=2)
for start in range(0,len(selected),48):
 sheet=Image.new('RGB',(1200,1200),'white');d=ImageDraw.Draw(sheet)
 for k,r in enumerate(selected[start:start+48]):
  with Image.open(ROOT/r['path']) as im:im=ImageOps.contain(im.convert('RGB'),(194,115))
  x=k%6*200;z=k//6*150;sheet.paste(im,(x+(194-im.width)//2,z));d.text((x+2,z+117),f"{start+k:03d} {r['new_class']} {r['path'].split('/')[0]}",fill='black');d.text((x+2,z+133),f"sim {r['original_similarity']:.2f}/{r['mobile_similarity']:.2f} margin {r['margin']:.3f}",fill='black')
 sheet.save(REC/f'extended_audit_{start//48:02d}.jpg',quality=95)
