import json,csv,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5';OUT=ROOT/'classification_copy_review'
index=json.loads((OUT/'VISUAL_REVIEW_INDEX.json').read_text());labels=json.loads((OUT/'visual_labels.json').read_text())
mapping={'C':'car','T':'truck','B':'bus','M':'motorcycle','Y':'bicycle','U':'uncertain','X':'non_vehicle','Q':'crop_quality_issue'}
rows=[]
for k,code in labels.items():
 r=index[int(k)];label=r['class_name'] if code=='=' else mapping[code]
 flag='' if label==r['class_name'] else (('custom_policy_difference' if r['source']=='coco' else 'clear_class_mismatch') if label in ['car','truck','bus','motorcycle','bicycle'] else label)
 rows.append({'sample_index':int(k),'path':r['path'],'split':r['split'],'source':r['source'],'folder_class':r['class_name'],'visually_suggested_class':label,'review_flag':flag,'sample_reason':r['sample_reason'],'basis':'Assistant inspected numbered contact-sheet image; pickup=truck; minivan=car; paths and classes record state before corrections'})
rows.sort(key=lambda r:r['sample_index'])
for name,rr in [('VISUAL_REVIEW.csv',rows),('VISUAL_FLAGS.csv',[r for r in rows if r['review_flag']])]:
 with open(OUT/name,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rr)
print('VISUALLY_REVIEWED',len(rows),'FLAGS',dict(collections.Counter(r['review_flag'] for r in rows if r['review_flag'])),flush=True)
