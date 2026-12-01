import csv,json,os,shutil,collections
from pathlib import Path
ROOT=(Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5').resolve();READY=ROOT/'classification_ready';OUT=ROOT/'classification_copy_review'
SPLITS=['train','valid','test'];SOURCES=['aic21','coco']
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 tmp=p.with_suffix(p.suffix+'.tmp')
 with open(tmp,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def safe(rel):
 p=(ROOT/rel).resolve();p.relative_to(ROOT);return p
ledger=OUT/'READY_SOURCE_FIRST_MOVES.csv';assert not ledger.exists(),'Migration exists; reconcile rather than reapply'
plans=[]
for source in SOURCES:
 assert not (READY/source).exists()
 for split in SPLITS:
  old=f'classification_ready/{split}/{source}';new=f'classification_ready/{source}/{split}'
  assert not safe(new).exists()
  if safe(old).is_dir():plans.append({'old_folder':old,'new_folder':new,'source':source,'split':split})
assert len(plans) in [5,6]
snapshot=OUT/'metadata_before_source_first';snapshot.mkdir(exist_ok=True)
outnames=['CLASSIFICATION_COPY_MANIFEST.csv','VISUALLY_VERIFIED_FIRST_BATCH.csv','CLASS_EXAMPLES_INDEX.csv','AIC21_CLASS_EXAMPLES_INDEX.csv','AIC21_CLIP_GROUPS.csv','AIC21_CAMERA_GROUPS.csv','READY_EXAMPLES_INDEX.csv']
readynames=['manifest.csv','visually_reviewed_subset.csv','clip_groups.csv','camera_groups.csv']
for base,names,prefix in [(OUT,outnames+['EXPORT_LAYOUT.json','LEAKAGE_RECHECK_SUMMARY.json','LEAKAGE_RECHECK_TH.md'],'audit_'),(READY,readynames+['README_TH.md'],'ready_')]:
 for n in names:
  if (base/n).exists():shutil.copy2(base/n,snapshot/(prefix+n))
write(ledger,plans)
for p in plans:
 src=safe(p['old_folder']);dst=safe(p['new_folder']);dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst)
for source in SOURCES:
 for split in SPLITS:safe(f'classification_ready/{source}/{split}').mkdir(exist_ok=True)
for split in SPLITS:
 p=safe('classification_ready/'+split);assert not any(p.iterdir());p.rmdir()
def updated(path):
 full=path.startswith('classification_ready/');rel=path.removeprefix('classification_ready/') if full else path
 parts=Path(rel).parts
 if len(parts)>=2 and parts[0] in SPLITS and parts[1] in SOURCES:
  rel='/'.join([parts[1],parts[0],*parts[2:]])
 return ('classification_ready/' if full else '')+rel
for base,names in [(OUT,outnames),(READY,readynames)]:
 for n in names:
  p=base/n
  if not p.exists():continue
  rr=read(p)
  for r in rr:
   for field in ['path','folder']:
    if field in r:r[field]=updated(r[field])
  write(p,rr)
rows=read(READY/'manifest.csv');reviewed=read(READY/'visually_reviewed_subset.csv');counts=collections.Counter((r['source'],r['split']) for r in rows)
for source in SOURCES:
 for name,rr in [('manifest.csv',rows),('visually_reviewed_subset.csv',reviewed)]:
  subset=[dict(r,path=r['path'].removeprefix(source+'/')) for r in rr if r['source']==source];write(READY/source/name,subset)
 desc='ภายใน split แยก <กล้อง>/<คลิป>/<class>/<รูป>; แต่ละกล้องอยู่เพียง split เดียว รวม dawn/rain/snow ใช้ camera_id เป็นกลุ่มหากแบ่งข้อมูลใหม่' if source=='aic21' else 'ภายใน split แยก <class>/<รูป>; ทุก crop จากภาพ COCO ต้นฉบับเดียวกันอยู่ split เดียว test ว่างตามการแบ่งชุดเดิม'
 (READY/source/'README_TH.md').write_text(f'# {source}\n\nมี train / valid / test\n\n{desc}\n\nmanifest.csv ในโฟลเดอร์นี้ใช้ path relative ต่อโฟลเดอร์ {source} และ class_name เป็น label กระบะ = truck, minivan = car\n',encoding='utf-8')
p=OUT/'EXPORT_LAYOUT.json';layout=json.loads(p.read_text(encoding='utf-8'));layout.update(source_first=True,folders={source+'/'+split:f'classification_ready/{source}/{split}' for source in SOURCES for split in SPLITS},aic21_layout='aic21/<split>/<camera_id>/<clip>/<class>/<image>',coco_layout='coco/<split>/<class>/<image>');p.write_text(json.dumps(layout,indent=2),encoding='utf-8')
table='\n'.join(f'| {source} | {counts[source,"train"]:,} | {counts[source,"valid"]:,} | {counts[source,"test"]:,} |' for source in SOURCES)
text=f'''# Dataset พร้อมส่ง: เลือก source ก่อน split

```
classification_ready/
  aic21/
    train/<กล้อง>/<คลิป>/<class>/<รูป>
    valid/<กล้อง>/<คลิป>/<class>/<รูป>
    test/<กล้อง>/<คลิป>/<class>/<รูป>
    manifest.csv
  coco/
    train/<class>/<รูป>
    valid/<class>/<รูป>
    test/  (ว่าง)
    manifest.csv
  manifest.csv
```

| Source | train | valid | test |
|---|---:|---:|---:|
{table}

รวม {len(rows):,} ภาพ คง split/class/ไฟล์ภาพเดิมทั้งหมด กระบะ = truck, minivan = car

ใช้ manifest.csv ที่รากสำหรับทั้งชุด (path relative ต่อ classification_ready) หรือ manifest.csv ภายใน aic21/coco สำหรับ source เดียว (path relative ต่อ source นั้น) visually_reviewed_subset.csv คือภาพที่เปิดตรวจด้วยสายตาแล้วในรอบ audit ไม่ได้ยืนยัน label ทั้งล็อต

AIC21: รวม 20 กล้อง / 31 คลิป ทุกคลิปของกล้องเดียวกันรวม dawn/rain/snow อยู่ split เดียว รายละเอียดอยู่ camera_groups.csv และ clip_groups.csv ห้ามแบ่งเฟรมจากกล้องเดียวกันข้ามชุดเมื่อแบ่งใหม่

COCO: จัดกลุ่มด้วย original image ID ทุก crop จากภาพต้นฉบับเดียวกันอยู่ split เดียว test ไม่มีภาพตาม split เดิม ไม่ได้สุ่มแบ่งใหม่

อ่าน class_name จาก manifest สำหรับ AIC21 อย่าใช้ ImageFolder ที่โฟลเดอร์ split โดยตรง เพราะชั้นแรกเป็นกล้อง; COCO ชั้นแรกภายใน split เป็น class

ภาพที่แยกออกยังอยู่ ../classification_copy_review/held_out นอกล็อตนี้ ผลตรวจล่าสุดอยู่ ../classification_copy_review/LEAKAGE_RECHECK_TH.md ขอบเขตตรวจคือภาพเหมือนกันทุกไบต์และกลุ่มต้นทางข้ามชุด ยังไม่ได้ทำ vehicle re-identification ข้ามกล้องหรือค้น near-duplicate ทางภาพครบทุกภาพ
'''
(READY/'README_TH.md').write_text(text,encoding='utf-8')
notice='> โครงสร้างล่าสุด: `classification_ready/aic21/<split>/<camera>/<clip>/<class>/<รูป>` และ `classification_ready/coco/<split>/<class>/<รูป>` เปลี่ยนลำดับโฟลเดอร์เท่านั้น ใช้ manifest ล่าสุดที่รากหรือภายใน source\n\n'
for n in ['COPY_REVIEW_REPORT_TH.md','CLIP_GROUP_LAYOUT_TH.md']:
 p=OUT/n
 if p.exists():p.write_text(notice+p.read_text(encoding='utf-8'),encoding='utf-8')
p=OUT/'COPY_FINAL_SUMMARY.json';s=json.loads(p.read_text());s.update(aic21_layout=layout['aic21_layout'],coco_layout=layout['coco_layout'],source_first=True);p.write_text(json.dumps(s,indent=2),encoding='utf-8')
summary={'total_images':len(rows),'by_source_split':{'/'.join(k):v for k,v in counts.items()},'split_assignment_changed':False,'image_content_changed':False,'verification':'pending post-move recheck'}
(OUT/'SOURCE_FIRST_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print('SOURCE_FIRST_COMPLETE',json.dumps(summary),flush=True)
