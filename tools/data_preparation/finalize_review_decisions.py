import csv,json,collections,re,random
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from refine_notsure_review import ROOT,REC,load
paths,features,_,_,ann=load();gold={r['path']:r for r in ann};index={p:i for i,p in enumerate(paths)}
f=np.asarray(features,dtype=np.float32);m=np.asarray(np.load(REC/'mobileclip_features.npy'),dtype=np.float32)
ph=np.load(REC/'perceptual_hashes.npy');aspect=np.load(REC/'crop_aspects.npy')
with open(REC/'candidate_decisions.csv',encoding='utf-8-sig',newline='') as h:rows=list(csv.DictReader(h))
lookup={r['path']:r for r in rows};scopes=collections.defaultdict(list)
for i,p in enumerate(paths):scopes[(p.split('/')[0],re.search(r'aic_cam_(\d+)_',p).group(1))].append(i)
added=[];vetoed=[]
# Reject a known failure mode: a weak learned truck head overriding a strong passenger-car prediction.
for r in rows:
 if r['review_method'].startswith('auto_') and r['action']=='assign' and r['new_class']=='truck' and r.get('mobile_raw_class')=='car' and float(r.get('mobile_raw_probability') or 0)>=.85 and (r.get('mobile_proposed_class')!='truck' or float(r.get('mobile_head_probability') or 0)<.85):
  # Near-identical geometric matches can be resolved below with reviewed same-camera evidence.
  r.update(action='keep_uncertain',review_method='needs_visual_review',review_basis='Conflicting truck/passenger-car evidence; retain for visual review');vetoed.append(r['path'])
for scope,items in scopes.items():
 refs=[i for i in items if paths[i] in gold];y=np.array([gold[paths[i]]['visual_label'] for i in refs]);eligible=np.isin(y,['car','truck','bus','motorcycle','bicycle','non_vehicle_or_fragment'])
 for start in range(0,len(items),1024):
  ix=items[start:start+1024];sim=f[ix]@f[refs].T/2;mob=m[ix]@m[refs].T
  for k,j in enumerate(ix):
   p=paths[j];r=lookup[p]
   if p in gold or r['action']!='keep_uncertain':continue
   combined=(sim[k]+mob[k])/2;rank=np.argsort(-np.where(eligible,combined,-1))[:8]
   for best in rank:
    label=str(y[best]);ref=refs[best]
    if not eligible[best]:continue
    other=eligible&(y!=label);neg=~eligible
    margin=float(combined[best]-combined[other].max()) if other.any() else 1.
    negmax=float(combined[neg].max()) if neg.any() else -1.
    distance=(int(ph[j])^int(ph[ref])).bit_count();ratio=float(aspect[j]/max(aspect[ref],.001))
    if sim[k,best]>=.93 and mob[k,best]>=.94 and margin>=.03 and combined[best]>=negmax+.015 and distance<=8 and .75<=ratio<=1.33:
     r.update(action='non_vehicle' if label=='non_vehicle_or_fragment' else 'assign',new_class='' if label=='non_vehicle_or_fragment' else label,
      review_method='auto_reviewed_same_camera_geometric_match',review_basis=f'Same split/camera reviewed reference={paths[ref]}; original_similarity={sim[k,best]:.4f}; mobile_similarity={mob[k,best]:.4f}; pHash_distance={distance}; opposite_margin={margin:.4f}; pickup=truck; minivan=car')
     added.append(dict(r));break
fields=list(rows[0])
with open(REC/'final_decisions.csv','w',encoding='utf-8-sig',newline='') as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
print('VETOED',len(vetoed),'GEOMETRIC_ADDED',len(added),'COUNTS',dict(collections.Counter((r['action'],r['new_class']) for r in rows)),flush=True)
random.Random(1727).shuffle(added);selected=added[:96]
non=[r for r in rows if r['action']=='non_vehicle' and r['review_method'].startswith('auto')];random.Random(1728).shuffle(non);selected+=non[:48]
with open(REC/'geometric_audit_index.json','w') as h:json.dump(selected,h,indent=2)
for start in range(0,len(selected),48):
 sheet=Image.new('RGB',(1200,1200),'white');d=ImageDraw.Draw(sheet)
 for k,r in enumerate(selected[start:start+48]):
  with Image.open(ROOT/r['path']) as im:im=ImageOps.contain(im.convert('RGB'),(194,115))
  x=k%6*200;z=k//6*150;sheet.paste(im,(x+(194-im.width)//2,z));d.text((x+2,z+117),f"{start+k:03d} {r['new_class'] or r['action']} {r['path'].split('/')[0]}",fill='black')
 sheet.save(REC/f'geometric_audit_{start//48:02d}.jpg',quality=95)
