import os
os.environ.setdefault('OMP_NUM_THREADS','6')
import csv,json,argparse,collections,random
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from PIL import Image,ImageOps,ImageDraw
from refine_notsure_review import score,ROOT,REC

def combined(round_name='combined',audit=0):
 paths,original_features,original_rows,refs=score(round_name+'_original')
 index={p:i for i,p in enumerate(paths)}
 mobile=np.load(REC/'mobileclip_features.npy',mmap_mode='r')
 with open(REC/'mobileclip_predictions.csv',encoding='utf-8-sig',newline='') as f:
  mr=[r for r in csv.DictReader(f) if not r['error']]
 ready={int(r['feature_index']) for r in mr}
 training={p:r for p,r in refs.items() if p.startswith('train/') and index[p] in ready}
 ai=np.array([index[p] for p in training]);y=np.array([training[p]['visual_label'] for p in training])
 tx=np.asarray(mobile[ai],dtype=np.float32)
 good=np.linalg.norm(tx,axis=1)>.5;ai=ai[good];y=y[good];tx=tx[good]
 known=np.isin(y,['car','truck'])
 model=LogisticRegression(C=10,class_weight='balanced',max_iter=1500).fit(tx[known],y[known])
 originals={r['path']:r for r in original_rows};result=[]
 for start in range(0,len(mr),2048):
  chunk=mr[start:start+2048];ix=[int(r['feature_index']) for r in chunk];xx=np.asarray(mobile[ix],dtype=np.float32)
  probs=model.predict_proba(xx);top=probs.argmax(-1);sims=xx@tx.T
  for k,j in enumerate(ix):
   matches=np.where(ai==j)[0]
   if len(matches):sims[k,matches]=-1
  near=np.argsort(-sims,axis=1)[:,:8];nn=np.take_along_axis(sims,near,axis=1)
  for k,r in enumerate(chunk):
   o=originals.get(r['path'])
   if not o:continue
   label=str(model.classes_[top[k]]);p=float(probs[k,top[k]])
   w=np.exp((nn[k]-nn[k,0])*30);vote=float(w[y[near[k]]==label].sum()/w.sum())
   nearest_label=str(y[near[k,0]]);raw_label=r['proposed_class'];raw_p=float(r['class_probability'])
   same=o['proposed_class']==label
   accepted_original=o['accepted_automatically']=='True' and (same or p<.90)
   accepted_mobile=(same and min(float(o['model1_probability']),float(o['model2_probability']))>=.60
                    and p>=.85 and nearest_label==label and vote>=.75 and nn[k,0]>=.85
                    and (raw_label==label or (raw_p<.70 and nn[k,0]>=.93)))
   exact=(same and nearest_label==label and nn[k,0]>=.97 and float(o['nearest_similarity'])>=.93
          and all(z==label for z in y[near[k,:3]]))
   auto=accepted_original or accepted_mobile or exact
   final_label=o['proposed_class'] if accepted_original else label
   action='assign' if auto else 'keep_uncertain';method='auto_reviewed_with_visual_references' if auto else 'needs_visual_review'
   basis=f"Train-only visual references; MobileCLIP head={label}:{p:.3f}; reference_similarity={float(nn[k,0]):.3f}; vote={vote:.3f}; independent_heads={o['proposed_class']}:{o['probability']:.3f}; pickup=truck; minivan=car"
   manual=refs.get(r['path'],{}).get('visual_label','')
   if manual in ['car','truck','bus','motorcycle','bicycle']:
    action='assign';final_label=manual;method='assistant_visual_review';basis=refs[r['path']]['basis']
   elif manual=='non_vehicle_or_fragment':
    action='non_vehicle';final_label='';method='assistant_visual_review';basis=refs[r['path']]['basis']
   elif manual=='uncertain':
    action='keep_uncertain';final_label='';method='needs_visual_review';basis='Assistant inspected crop; vehicle body/type insufficiently visible'
   elif raw_label=='non_vehicle_or_fragment' and raw_p>=.95 and nearest_label=='non_vehicle_or_fragment' and nn[k,0]>=.90:
    action='non_vehicle';final_label='';method='auto_reviewed_with_visual_references';basis='Non-vehicle/fragment prediction agrees with a visually inspected non-vehicle reference; '+basis
   result.append({'path':r['path'],'action':action,'new_class':final_label,'review_method':method,'review_basis':basis,
     'mobile_head_probability':p,'mobile_proposed_class':label,'mobile_raw_class':raw_label,'mobile_raw_probability':raw_p,
     'nearest_reference':paths[int(ai[near[k,0]])],'nearest_similarity':float(nn[k,0]),'nearest_vote':vote,
     'independent_proposed_class':o['proposed_class'],'independent_probability':o['probability'],'manual_label':manual})
 with open(REC/(round_name+'_decisions.csv'),'w',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(result[0]));wr.writeheader();wr.writerows(result)
 print('COMBINED',len(result),dict(collections.Counter((r['action'],r['new_class']) for r in result)),flush=True)
 if audit:
  candidates=[r for r in result if r['action']=='assign' and not r['manual_label']]
  # Audit the lower-confidence tail as well as a random sample.
  random.Random(1710).shuffle(candidates)
  n=audit//2;selected=candidates[:n]
  tail=sorted([r for r in candidates[n:] if r['mobile_raw_class']!=r['new_class'] or r['mobile_head_probability']<.9],key=lambda r:r['mobile_head_probability'])
  selected+=tail[:audit-n]
  with open(REC/(round_name+'_audit_index.json'),'w',encoding='utf-8') as f:json.dump(selected,f,indent=2)
  for start in range(0,len(selected),48):
   sheet=Image.new('RGB',(1200,1200),'white');d=ImageDraw.Draw(sheet)
   for k,r in enumerate(selected[start:start+48]):
    try:
     with Image.open(ROOT/r['path']) as im:im=ImageOps.contain(im.convert('RGB'),(194,115))
     x=k%6*200;z=k//6*150;sheet.paste(im,(x+(194-im.width)//2,z))
     d.text((x+2,z+117),f"{start+k:03d} {r['new_class']} {r['mobile_head_probability']:.2f}",(0,0,0))
     d.text((x+2,z+133),f"NN {r['nearest_similarity']:.2f} raw {r['mobile_raw_class'][:8]}",(0,0,0))
    except Exception:pass
   sheet.save(REC/f'{round_name}_audit_{start//48:02d}.jpg',quality=95)
 return result

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--round',default='combined');ap.add_argument('--audit',type=int,default=0);a=ap.parse_args();combined(a.round,a.audit)
