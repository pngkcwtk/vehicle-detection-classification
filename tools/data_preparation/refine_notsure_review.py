import os
os.environ.setdefault('OMP_NUM_THREADS','6')
import csv,json,collections,argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.metrics import classification_report
from sklearn.cluster import MiniBatchKMeans
from PIL import Image,ImageOps,ImageDraw

ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5'
REC=ROOT/'review_records'
FEATURE_SPLIT=512  # ConvNeXt Pico: 512; RegNetY-004: 440.

def load():
    with open(REC/'feature_index.json',encoding='utf-8') as f:paths=json.load(f)
    x=np.load(REC/'features.npy',mmap_mode='r')
    with open(REC/'predictions.csv',encoding='utf-8-sig',newline='') as f:pred=list(csv.DictReader(f))
    ids=[int(r['feature_index']) for r in pred if not r['error']]
    annotations=[]
    for fn in ['seed_annotations.json','active_annotations.json','group_annotations.json','context_annotations.json']:
        if (REC/fn).exists():
            with open(REC/fn,encoding='utf-8') as f:annotations.extend(json.load(f))
    return paths,x,pred,ids,annotations

def score(round_name='round1',validate=False):
    paths,features,base,ids,ann=load();index={p:i for i,p in enumerate(paths)}
    # Keep all uncertain/fragment examples as negative references. They are never silently relabelled.
    refs={r['path']:r for r in ann if r['path'] in index}
    training_refs={p:r for p,r in refs.items() if p.startswith('train/')}
    ai=np.array([index[p] for p in training_refs]); y=np.array([training_refs[p]['visual_label'] for p in training_refs]);
    train=np.asarray(features[ai],dtype=np.float32)
    keep=np.linalg.norm(train,axis=1)>.1;ai=ai[keep];y=y[keep];train=train[keep]
    print('reference_labels',dict(collections.Counter(y)),flush=True)
    # The one-example bus class is manually applied only; train other categories.
    eligible=np.array([v in ('car','truck') for v in y]);ty=y[eligible];tx=train[eligible]
    if validate:
        estimator=LogisticRegression(C=30,class_weight='balanced',max_iter=1500)
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=17)
        pr=cross_val_predict(estimator,tx,ty,cv=cv)
        print('Reference-only cross-validation; repeated vehicle views can make this optimistic.\n'+classification_report(ty,pr,zero_division=0),flush=True)
    models=[]
    for a,b in [(0,FEATURE_SPLIT),(FEATURE_SPLIT,features.shape[1])]:
        model=LogisticRegression(C=30,class_weight='balanced',max_iter=1500).fit(tx[:,a:b],ty)
        models.append(model)
    rows=[]
    for start in range(0,len(ids),2048):
        ix=ids[start:start+2048];x=np.asarray(features[ix],dtype=np.float32)
        probabilities=[m.predict_proba(x[:,a:b]) for m,(a,b) in zip(models,[(0,FEATURE_SPLIT),(FEATURE_SPLIT,features.shape[1])])]
        p=(probabilities[0]+probabilities[1])/2;classes=models[0].classes_
        order=np.argsort(-p,axis=1);top=classes[order[:,0]]
        sims=x@train.T/2
        # Exclude a seed's own vector when evaluating nearest-reference evidence.
        for k,j in enumerate(ix):
            matches=np.where(ai==j)[0]
            if len(matches):sims[k,matches]=-1
        near=np.argsort(-sims,axis=1)[:,:8]; nn=np.take_along_axis(sims,near,axis=1)
        for k,j in enumerate(ix):
            label=str(top[k]); weights=np.exp((nn[k]-nn[k,0])*30)
            vote=float(weights[y[near[k]]==label].sum()/weights.sum())
            first=str(classes[probabilities[0][k].argmax()]);second=str(classes[probabilities[1][k].argmax()])
            p1=float(probabilities[0][k,order[k,0]]);p2=float(probabilities[1][k,order[k,0]])
            local_exact=(float(nn[k,0])>=.97 and all(z==label for z in y[near[k,:3]]))
            accepted=(label in ('car','truck') and y[near[k,0]]==label
                      and ((first==second==label and min(p1,p2)>=.80
                            and vote>=.80 and float(nn[k,0])>=.85)
                           or local_exact))
            rows.append({'path':paths[j],'feature_index':j,'proposed_class':label,'probability':float(p[k,order[k,0]]),
                         'model1_probability':p1,'model2_probability':p2,'nearest_similarity':float(nn[k,0]),
                         'nearest_vote':vote,'accepted_automatically':str(accepted),
                         'nearest_reference':paths[int(ai[near[k,0]])],
                         'manual_label':refs.get(paths[j],{}).get('visual_label','')})
    out=REC/f'{round_name}_scores.csv'
    with open(out,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('SCORED',len(rows),'accepted',sum(r['accepted_automatically']=='True' for r in rows),flush=True)
    return paths,features,rows,refs

def sheets(round_name,count=144,mode='active'):
    paths,features,rows,refs=score(round_name)
    if mode=='active':
        candidates=[r for r in rows if r['path'] not in refs and r['accepted_automatically']!='True']
        xx=np.asarray(features[[r['feature_index'] for r in candidates]],dtype=np.float32)
        km=MiniBatchKMeans(n_clusters=min(count,len(candidates)),random_state=17,batch_size=1024,n_init=3).fit(xx)
        selected=[]
        for center in km.cluster_centers_:
            k=int(np.argmin(((xx-center)**2).sum(1)));selected.append(candidates[k])
        # Deduplicate representatives if clusters are nearly identical.
        selected=list({r['path']:r for r in selected}.values())
    else:
        candidates=[r for r in rows if r['path'] not in refs and r['accepted_automatically']=='True']
        import random
        random.Random(17).shuffle(candidates)
        selected=candidates[:count]
    with open(REC/f'{round_name}_{mode}_index.json','w',encoding='utf-8') as f:json.dump(selected,f,indent=2)
    for start in range(0,len(selected),48):
        sheet=Image.new('RGB',(1200,1200),'white');d=ImageDraw.Draw(sheet)
        for k,r in enumerate(selected[start:start+48]):
            p=ROOT/r['path']
            try:
                with Image.open(p) as im:im=ImageOps.contain(im.convert('RGB'),(194,115))
                x=k%6*200;y=k//6*150;sheet.paste(im,(x+(194-im.width)//2,y))
                d.text((x+2,y+117),f"{start+k:03d} {r['proposed_class']} {r['probability']:.2f}",(0,0,0))
                d.text((x+2,y+133),f"NN {r['nearest_similarity']:.2f} vote {r['nearest_vote']:.2f}",(0,0,0))
            except Exception as e:print('IMAGE_ERROR',p,str(e),flush=True)
        sheet.save(REC/f'{round_name}_{mode}_{start//48:02d}.jpg',quality=95)
    print('SHEETS',mode,len(selected),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--round',default='round1');ap.add_argument('--mode',choices=['active','audit','score'],default='active');ap.add_argument('--count',type=int,default=144);ap.add_argument('--validate',action='store_true');args=ap.parse_args()
    if args.mode=='score':score(args.round,args.validate)
    else:sheets(args.round,args.count,args.mode)
