import os,json,csv,collections,argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
from refine_notsure_review import ROOT,REC,load
from record_group_annotations import record

def hashes(paths):
 out=REC/'perceptual_hashes.npy';aspect_file=REC/'crop_aspects.npy'
 if out.exists() and aspect_file.exists():return np.load(out),np.load(aspect_file)
 def one(p):
  im=cv2.imread(str(ROOT/p),cv2.IMREAD_GRAYSCALE)
  if im is None:return np.uint64(0),0.
  aspect=im.shape[1]/im.shape[0]
  z=cv2.dct(cv2.resize(im,(32,32)).astype(np.float32))[:8,:8].reshape(-1)
  bits=z>np.median(z[1:]);v=0
  for b in bits:v=(v<<1)|int(b)
  return np.uint64(v),aspect
 values=[]
 with ThreadPoolExecutor(max_workers=8) as pool:
  for i,value in enumerate(pool.map(one,paths),1):
   values.append(value)
   if i%10000==0:print('HASHED',i,len(paths),flush=True)
 h=np.array([r[0] for r in values],dtype=np.uint64);a=np.array([r[1] for r in values],dtype=np.float32)
 np.save(out,h);np.save(aspect_file,a);return h,a

def decide(combined_file='final_combined_decisions.csv',out_name='final_decisions.csv'):
 record()
 paths,feature,base,ids,ann=load();index={p:i for i,p in enumerate(paths)}
 feat=np.asarray(feature,dtype=np.float32);gold={r['path']:r for r in ann if r['path'] in index}
 phash,aspect=hashes(paths)
 with open(REC/'visual_groups.json',encoding='utf-8') as f:groups=json.load(f)
 with open(REC/'group_labels.json',encoding='utf-8') as f:group_labels=json.load(f)
 model={}
 if (REC/combined_file).exists():
  with open(REC/combined_file,encoding='utf-8-sig',newline='') as f:model={r['path']:r for r in csv.DictReader(f)}
 result={p:{'path':p,'action':'keep_uncertain','new_class':'','review_method':'needs_visual_review',
            'review_basis':'Insufficient consistent visual evidence to assign a vehicle class'} for p in paths}
 for p,r in model.items():
  if p in result:result[p].update(r)
 canonical={'car','truck','bus','motorcycle','bicycle'}
 for gi,g in enumerate(groups):
  if str(gi) not in group_labels:continue
  members=g['members']; refs=[j for j in members if paths[j] in gold]
  positives=[j for j in refs if gold[paths[j]]['visual_label'] in canonical]
  negatives=[j for j in refs if gold[paths[j]]['visual_label'] not in canonical]
  nonvehicles=[j for j in refs if gold[paths[j]]['visual_label']=='non_vehicle_or_fragment']
  if nonvehicles:
   ns=feat[members]@feat[nonvehicles].T/2
   ps=feat[members]@feat[positives].T/2 if positives else None
   for k,j in enumerate(members):
    if paths[j] in gold:continue
    a=int(ns[k].argmax());ref=nonvehicles[a];sim=float(ns[k,a])
    other=float(ps[k].max()) if ps is not None else -1.
    distance=(int(phash[j])^int(phash[ref])).bit_count();ratio=float(aspect[j]/max(aspect[ref],.001))
    if sim>=.96 and sim-other>=.03 and distance<=8 and .7<=ratio<=1.43:
     result[paths[j]].update({'action':'non_vehicle','new_class':'','review_method':'auto_reviewed_same_camera_visual_references',
        'review_basis':f"Non-vehicle/fragment matches visually inspected same-camera reference={paths[ref]}; similarity={sim:.4f}; perceptual_hash_distance={distance}"})
  if not positives:continue
  y=np.array([gold[paths[j]]['visual_label'] for j in positives]); pure=len(set(y))==1 and not negatives
  zz=feat[members]@feat[positives].T/2
  neg=feat[members]@feat[negatives].T/2 if negatives else None
  for k,j in enumerate(members):
   path=paths[j]
   if path in gold:continue
   order=np.argsort(-zz[k]);best=int(order[0]);label=str(y[best]);sim=float(zz[k,best]);ref=positives[best]
   other=zz[k,y!=label];margin=sim-float(other.max()) if len(other) else 1.
   neg_sim=float(neg[k].max()) if neg is not None else -1.
   distance=(int(phash[j])^int(phash[ref])).bit_count();ratio=float(aspect[j]/max(aspect[ref],.001))
   threshold=.87 if pure else .90;maximum_distance=18 if pure else 16
   accepted=(sim>=threshold and margin>=.03 and sim>=neg_sim+.01 and distance<=maximum_distance and .65<=ratio<=1.54)
   if accepted:
    result[path].update({'action':'assign','new_class':label,'review_method':'auto_reviewed_same_camera_visual_references',
      'review_basis':f"Same-camera/same-split visually reviewed group={g['group_id']}; reference={paths[ref]}; feature_similarity={sim:.4f}; opposite_class_margin={margin:.4f}; perceptual_hash_distance={distance}; pickup=truck; minivan=car"})
  if gi%100==0:print('GROUP_DECISIONS',gi,flush=True)
 # Direct visual evidence has priority over automatic decisions.
 for path,r in gold.items():
  label=r['visual_label']
  if label in canonical:action='assign';new=label;method='assistant_visual_review'
  elif label=='non_vehicle_or_fragment':action='non_vehicle';new='';method='assistant_visual_review'
  else:action='keep_uncertain';new='';method='needs_visual_review'
  result[path].update({'action':action,'new_class':new,'review_method':method,'review_basis':r['basis']})
 rows=list(result.values());fields=list(dict.fromkeys(key for r in rows for key in r))
 with open(REC/out_name,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 print('DECISION_COUNTS',dict(collections.Counter((r['action'],r['review_method']) for r in rows)),flush=True)
 print('DIRECT_VISUAL_UNIQUE',len(gold),'GROUPS_REVIEWED',len(group_labels),flush=True)
 return rows

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--combined',default='final_combined_decisions.csv');ap.add_argument('--out',default='final_decisions.csv');a=ap.parse_args();decide(a.combined,a.out)
