import csv,json,os,shutil,collections
from pathlib import Path
ROOT=(Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5').resolve();READY=ROOT/'classification_ready';OUT=ROOT/'classification_copy_review';PARENTS={}
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 tmp=p.with_suffix(p.suffix+'.tmp')
 with open(tmp,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def safe(rel):
 p=Path(rel);key=p.parent.as_posix()
 if key not in PARENTS:
  parent=(ROOT/p.parent).resolve();parent.relative_to(ROOT);PARENTS[key]=parent
 return PARENTS[key]/p.name
ledger=OUT/'READY_CAMERA_CLASS_FLATTEN_MOVES.csv';assert not ledger.exists(),'Existing migration ledger; reconcile before rerun'
inventory=read(OUT/'PRE_CAMERA_FLATTEN_INVENTORY.csv');inventory_by_hash={r['sha256']:r['path'] for r in inventory}
assert len(inventory)==len(inventory_by_hash)==144899
rows=read(READY/'manifest.csv');plans=[];reserved=set();clipdirs=set()
for r in rows:
 if r['source']!='aic21':continue
 manifest_old='classification_ready/'+r['path'];old='classification_ready/'+inventory_by_hash[r['content_sha256']];parts=Path(r['path']).parts
 assert len(parts)==6 and parts[0]=='aic21' and parts[2]==r['camera_id'] and parts[3]==Path(r['source_video']).stem and parts[4]==r['class_name'],r
 assert Path(old).parent.name==r['class_name'],'Existing folder class changed'
 new='/'.join(['classification_ready',parts[0],parts[1],parts[2],parts[4],Path(old).name])
 if new in reserved or (new!=old and safe(new).exists()):
  p=Path(new);base=p.stem+'__'+Path(r['source_video']).stem+'_'+r['content_sha256'][:8];i=1
  while True:
   new=(p.parent/(base+('' if i==1 else '_'+str(i))+p.suffix)).as_posix()
   if new not in reserved and not safe(new).exists():break
   i+=1
 assert safe(old).is_file(),old
 reserved.add(new)
 if len(Path(old).relative_to(Path('classification_ready')).parts)==6:clipdirs.add(str(Path(old).parent.parent.as_posix()))
 plans.append({'old_path':old,'manifest_old_path':manifest_old,'new_path':new,'split':r['split'],'camera_id':r['camera_id'],'class_name':r['class_name'],'source_video':r['source_video'],'sha256':r['content_sha256'],'action':'already_flat' if old==new else 'move'})
assert len(plans)==144899
files=[OUT/n for n in ['CLASSIFICATION_COPY_MANIFEST.csv','VISUALLY_VERIFIED_FIRST_BATCH.csv','CLASS_EXAMPLES_INDEX.csv','AIC21_CLASS_EXAMPLES_INDEX.csv','READY_EXAMPLES_INDEX.csv','AIC21_CLIP_GROUPS.csv','EXPORT_LAYOUT.json','LEAKAGE_RECHECK_SUMMARY.json']]+[READY/n for n in ['manifest.csv','visually_reviewed_subset.csv','clip_groups.csv','README_TH.md']]+[READY/'aic21'/n for n in ['manifest.csv','visually_reviewed_subset.csv','README_TH.md']]
snapshot=OUT/'metadata_before_camera_class_flatten';snapshot.mkdir(exist_ok=True)
for p in files:
 if p.exists():shutil.copy2(p,snapshot/('__'.join(p.relative_to(ROOT).parts)))
write(ledger,plans)
for folder in {str(Path(p['new_path']).parent.as_posix()) for p in plans}:
 path=(ROOT/folder).resolve();path.relative_to(ROOT);path.mkdir(parents=True,exist_ok=True)
print('FLATTEN_PLAN',len(plans),flush=True)
for i,p in enumerate(plans,1):
 if p['old_path']!=p['new_path']:
  src=safe(p['old_path']);dst=safe(p['new_path']);assert not dst.exists();src.rename(dst)
 if i%25000==0:print('FLATTEN_MOVED',i,flush=True)
mapping={}
for p in plans:
 for initial in [p['old_path'],p['manifest_old_path']]:
  for prefix in ['', 'classification_ready/','classification_ready/aic21/']:
   old=initial.removeprefix(prefix) if prefix else initial;new=p['new_path'].removeprefix(prefix) if prefix else p['new_path'];mapping[old]=new
for p in files:
 if p.suffix!='.csv' or not p.exists():continue
 rr=read(p)
 for r in rr:
  if 'path' in r:r['path']=mapping.get(r['path'],r['path'])
  if p.name in ['clip_groups.csv','AIC21_CLIP_GROUPS.csv']:
   r['folder']=Path(r['folder']).parent.as_posix();r['selection']='Filter manifest by source_video='+r['source_video']
 write(p,rr)
# Remove only directories confirmed empty; never recursively delete files.
for folder in sorted(clipdirs):
 p=(ROOT/folder).resolve();p.relative_to(ROOT)
 for child in list(p.iterdir()):
  assert child.is_dir() and not any(child.iterdir()),child;child.rmdir()
 assert not any(p.iterdir());p.rmdir()
p=OUT/'EXPORT_LAYOUT.json';layout=json.loads(p.read_text(encoding='utf-8'));layout.update(aic21_layout='aic21/<split>/<camera_id>/<class>/<image>',clip_subfolders=False);p.write_text(json.dumps(layout,indent=2),encoding='utf-8')
for p in [READY/'README_TH.md',READY/'aic21'/'README_TH.md']:
 text=p.read_text(encoding='utf-8').replace('<กล้อง>/<คลิป>/<class>/<รูป>','<กล้อง>/<class>/<รูป>').replace('<camera_id>/<clip>/<class>/<image>','<camera_id>/<class>/<image>')
 text+='\n\nอัปเดต: ยุบชั้นคลิปแล้ว ภายใน AIC21 เป็น split → กล้อง → คลาส → รูป เช่น aic21/train/cam_4/truck/ ชื่อคลิปต้นทางยังอยู่ใน source_video และ source_frame ของ manifest ใช้ clip_groups.csv ร่วมกับตัวกรอง source_video เพื่อดูภาพของคลิปหนึ่ง เนื่องจากคลิปของกล้องเดียวกันรวมอยู่โฟลเดอร์กล้องเดียวแล้ว\n';p.write_text(text,encoding='utf-8')
notice='> โครงสร้างล่าสุด AIC21: `classification_ready/aic21/<split>/<camera_id>/<class>/<รูป>` ยุบชั้นคลิปแล้ว ชื่อคลิปต้นทางอยู่ใน manifest\n\n'
for n in ['COPY_REVIEW_REPORT_TH.md','CLIP_GROUP_LAYOUT_TH.md']:
 p=OUT/n
 if p.exists():p.write_text(notice+p.read_text(encoding='utf-8'),encoding='utf-8')
p=OUT/'COPY_FINAL_SUMMARY.json';s=json.loads(p.read_text());s.update(aic21_layout=layout['aic21_layout'],clip_subfolders=False);p.write_text(json.dumps(s,indent=2),encoding='utf-8')
(OUT/'CAMERA_CLASS_FLATTEN_SUMMARY.json').write_text(json.dumps({'images_moved':len(plans),'layout':layout['aic21_layout'],'split_changed':False,'source_clip_metadata_preserved':True,'verification':'pending'},indent=2),encoding='utf-8')
print('FLATTEN_COMPLETE',len(plans),flush=True)
