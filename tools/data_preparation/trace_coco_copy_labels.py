import csv,json,zipfile,re,collections
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];OUT=BASE/'vehicle_classification_dataset_grouped_v5/classification_copy_review'
with open(OUT/'IMAGE_AUDIT.csv',encoding='utf-8-sig',newline='') as f:rows=[r for r in csv.DictReader(f) if r['source']=='coco']
result=[]
with zipfile.ZipFile(BASE/'tools/review_models/annotations_trainval2017.zip') as z:
 for source in ['train2017','val2017']:
  data=json.loads(z.read('annotations/instances_'+source+'.json'));cats={c['id']:c['name'] for c in data['categories']};annotations={a['id']:a for a in data['annotations']};dims={i['id']:(i['width'],i['height']) for i in data['images']}
  for r in rows:
   name=Path(r['path']).stem;m=re.match(r'(train2017|val2017)_(\d+)_(\d+)',name)
   if not m or m.group(1)!=source:continue
   aid=int(m.group(3));a=annotations.get(aid);image_id=int(m.group(2));category=cats.get(a['category_id'],'') if a else '';image_matches=bool(a and a['image_id']==image_id)
   result.append({'path':r['path'],'folder_class':r['class_name'],'coco_annotation_id':aid,'coco_image_id':image_id,'source_category':category,'source_image_matches':image_matches,'folder_category_matches_source':category==r['class_name'],'iscrowd':a.get('iscrowd','') if a else '', 'bbox':json.dumps(a['bbox']) if a else '', 'source_dimensions':json.dumps(dims.get(image_id)), 'source_annotation_missing':not bool(a)})
  print('TRACED',source,len(result),flush=True)
with open(OUT/'COCO_SOURCE_TRACE.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
summary={'traced':len(result),'missing_annotations':sum(r['source_annotation_missing'] for r in result),'image_id_mismatches':sum(not r['source_image_matches'] for r in result),'category_mapping_mismatches':sum(not r['folder_category_matches_source'] for r in result),'crowd_annotations':sum(r['iscrowd']==1 for r in result)}
(OUT/'COCO_SOURCE_TRACE_SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
for r in result:
 if any(i in r['path'] for i in ['000000082894_000002053987','000000301634_000002054301','000000114087_000002053573','000000551018_000001799257']):print('EXAMPLE',r,flush=True)
