import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import json,csv,collections,math,random,re
from pathlib import Path
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from PIL import Image,ImageOps,ImageDraw
from refine_notsure_review import ROOT,REC

def build():
 with open(REC/'feature_index.json',encoding='utf-8') as f:paths=json.load(f)
 feat=np.asarray(np.load(REC/'features.npy',mmap_mode='r'),dtype=np.float32)
 with open(REC/'full_original_scores.csv',encoding='utf-8-sig',newline='') as f:scores={r['path']:r for r in csv.DictReader(f)}
 ann=[]
 for fn in ['seed_annotations.json','active_annotations.json']:
  with open(REC/fn,encoding='utf-8') as f:ann+=json.load(f)
 gold={r['path']:r['visual_label'] for r in ann}
 bycamera=collections.defaultdict(list)
 for i,p in enumerate(paths):
  m=re.search(r'aic_cam_(\d+)(?:_(rain|dawn))?_',Path(p).name)
  camera=m.group(0) if m else 'unknown'
  bycamera[(p.split('/')[0],camera)].append(i)
 rng=np.random.default_rng(17)
 with threadpool_limits(limits=2):
  pca=PCA(n_components=64,svd_solver='randomized',random_state=17).fit(feat[rng.choice(len(paths),min(10000,len(paths)),replace=False)])
  reduced=pca.transform(feat)
  clusters=[];gid=0
  for scope,ids in bycamera.items():
   x=reduced[ids];n=max(1,round(len(ids)/80))
   if n==1:assign=np.zeros(len(ids),dtype=int)
   else:assign=MiniBatchKMeans(n_clusters=n,batch_size=512,n_init=1,max_iter=30,max_no_improvement=5,random_state=17).fit_predict(x)
   for k in np.unique(assign):
    members=np.array(ids)[assign==k];z=feat[members];center=z.mean(0);center/=np.linalg.norm(center)
    sim=z@center/np.sqrt(2);order=np.argsort(-sim);selected=[int(members[order[0]]),int(members[order[-1]])]
    pred=collections.Counter(scores[paths[int(j)]]['proposed_class'] for j in members)
    for category in ['car','truck']:
     options=[int(j) for j in members if scores[paths[int(j)]]['proposed_class']==category]
     if options:selected.append(max(options,key=lambda j:float(scores[paths[j]]['probability'])))
    for frac in [.5,.25,.75]:selected.append(int(members[order[min(len(order)-1,int(len(order)*frac))]]))
    selected=list(dict.fromkeys(selected))[:5]
    known=collections.Counter(gold[paths[int(j)]] for j in members if paths[int(j)] in gold)
    conflict=bool(known.get('car') and known.get('truck')) or bool(known.get('non_vehicle_or_fragment')) or bool(known.get('bus'))
    clusters.append({'group_id':gid,'scope':scope,'count':len(members),'members':[int(j) for j in members],
      'samples':selected,'sample_paths':[paths[j] for j in selected],'known_labels':dict(known),'head_labels':dict(pred),
      'conflicting_known_labels':conflict,'minimum_center_similarity':float(sim.min()),
      'similarities':[float(v) for v in sim]})
    gid+=1
   print('CLUSTERED',scope,len(ids),n,flush=True)
 clusters.sort(key=lambda r:(r['conflicting_known_labels'],-r['count']))
 with open(REC/'visual_groups.json','w',encoding='utf-8') as f:json.dump(clusters,f)
 # Highest-coverage groups first. A row is five representative images of one group.
 for begin in range(0,min(240,len(clusters)),6):
  sheet=Image.new('RGB',(1200,6*180),'white');d=ImageDraw.Draw(sheet)
  for row,g in enumerate(clusters[begin:begin+6]):
   y=row*180
   info=f"{begin+row:03d} GROUP {g['group_id']} n={g['count']} minSim={g['minimum_center_similarity']:.2f} known={g['known_labels']}"
   d.text((3,y),info,(0,0,0))
   for col,path in enumerate(g['sample_paths']):
    try:
     with Image.open(ROOT/path) as im:im=ImageOps.contain(im.convert('RGB'),(234,145))
     sheet.paste(im,(col*240+(234-im.width)//2,y+20))
    except Exception:pass
  sheet.save(REC/f'groups_{begin//6:02d}.jpg',quality=95)
 print('GROUPS',len(clusters),'top240_images',sum(g['count'] for g in clusters[:240]),flush=True)

if __name__=='__main__':build()
