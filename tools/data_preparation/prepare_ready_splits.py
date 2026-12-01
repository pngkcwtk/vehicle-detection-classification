import csv,json,os,shutil,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5';ROOT=ROOT.resolve()
OUT=ROOT/'classification_copy_review';READY=ROOT/'classification_ready'
names={'train':'train','val':'valid','test':'test'}
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 tmp=p.with_suffix(p.suffix+'.tmp')
 with open(tmp,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def changed(path):
 for old,new in names.items():
  prefix=old+' - Copy/'
  if path.startswith(prefix):return 'classification_ready/'+new+'/'+path[len(prefix):]
 return path
assert not READY.exists(),'Ready destination already exists; reconcile before moving'
plan=[]
for old,new in names.items():
 src=(ROOT/(old+' - Copy')).resolve();dst=(READY/new).resolve()
 src.relative_to(ROOT);dst.relative_to(ROOT)
 assert src.is_dir() and not dst.exists()
 plan.append({'old_folder':src.relative_to(ROOT).as_posix(),'new_folder':dst.relative_to(ROOT).as_posix(),'previous_split':old,'split':new})
rows=read(OUT/'CLASSIFICATION_COPY_MANIFEST.csv')
assert all(any(r['path'].startswith(old+' - Copy/') and r['split']==old for old in names) for r in rows)
backup=OUT/'metadata_before_ready_splits';backup.mkdir(exist_ok=True)
files=['CLASSIFICATION_COPY_MANIFEST.csv','VISUALLY_VERIFIED_FIRST_BATCH.csv','CLASS_EXAMPLES_INDEX.csv','AIC21_CLASS_EXAMPLES_INDEX.csv','AIC21_CLIP_GROUPS.csv']
for n in files:
 if (OUT/n).exists():shutil.copy2(OUT/n,backup/n)
write(OUT/'READY_SPLIT_DIRECTORY_MOVES.csv',plan)
READY.mkdir()
for p in plan:(ROOT/p['old_folder']).rename(ROOT/p['new_folder'])
for n in files:
 if not (OUT/n).exists():continue
 rr=read(OUT/n)
 for r in rr:
  for field in ['path','folder']:
   if field in r:r[field]=changed(r[field])
  if r.get('split') in names:r['split']=names[r['split']]
 write(OUT/n,rr)
current=read(OUT/'CLASSIFICATION_COPY_MANIFEST.csv')
export=[]
for r in current:
 r=dict(r);r['path']=r['path'].removeprefix('classification_ready/');export.append(r)
write(READY/'manifest.csv',export)
first=read(OUT/'VISUALLY_VERIFIED_FIRST_BATCH.csv')
for r in first:r['path']=r['path'].removeprefix('classification_ready/')
write(READY/'visually_reviewed_subset.csv',first)
cliprows=read(OUT/'AIC21_CLIP_GROUPS.csv')
for r in cliprows:r['folder']=r['folder'].removeprefix('classification_ready/')
write(READY/'clip_groups.csv',cliprows)
layout={'root':'classification_ready','folders':{new:'classification_ready/'+new for new in names.values()},'previous_split_names':names,'split_assignment_changed':False,'manifest':'classification_ready/manifest.csv'}
(OUT/'EXPORT_LAYOUT.json').write_text(json.dumps(layout,indent=2),encoding='utf-8')
p=OUT/'COPY_FINAL_SUMMARY.json';summary=json.loads(p.read_text());summary['by_split']=dict(collections.Counter(r['split'] for r in current));summary['export_root']='classification_ready';p.write_text(json.dumps(summary,indent=2),encoding='utf-8')
counts=collections.Counter(r['split'] for r in current)
text=f'''# Classification dataset พร้อมส่ง

คงการแบ่งชุดเดิม และเปลี่ยนชื่อ val เป็น valid ไม่สุ่มแบ่งรูปใหม่

| ชุด | ภาพ |
|---|---:|
| train | {counts['train']:,} |
| valid | {counts['valid']:,} |
| test | {counts['test']:,} |
| รวม | {len(current):,} |

โครงสร้าง:

```
classification_ready/
  train/aic21/<ชื่อคลิป>/<class>/<รูป>
  train/coco/<class>/<รูป>
  valid/aic21/<ชื่อคลิป>/<class>/<รูป>
  valid/coco/<class>/<รูป>
  test/aic21/<ชื่อคลิป>/<class>/<รูป>
```

test มี AIC21 เท่านั้นตาม split เดิม; ไม่ได้อ้างว่าสัดส่วนเป็น 80/10/10

ใช้ manifest.csv ในโฟลเดอร์นี้ path เป็น relative ต่อ classification_ready และ class อยู่ใน class_name อย่าใช้ ImageFolder ที่ train หรือ aic21 โดยตรง เพราะชั้นแรกคือ source/ชื่อคลิป ไม่ใช่ class

กติกา: กระบะ = truck, minivan = car ภาพกำกวม/ใช้ไม่ได้/ซ้ำที่แยกออกยังอยู่ใน classification_copy_review/held_out นอกล็อตนี้

แต่ละคลิปและทุกคลิปของกล้องเดียวกันอยู่ split เดียวกัน รวม dawn/rain/snow; COCO แบ่งตาม original image ID ห้ามสุ่มรูปจากคลิป/กล้องเดียวกันข้ามชุดเมื่อแบ่งใหม่

visually_reviewed_subset.csv คือ subset ที่เปิดตรวจภาพแล้วในรอบ audit ไม่ใช่การยืนยัน label ทั้งล็อต ส่วน clip_groups.csv แสดงจำนวนภาพแต่ละคลิป

ผลตรวจล่าสุดอยู่ ../classification_copy_review/LEAKAGE_RECHECK_TH.md ยังไม่ได้ยืนยันรถคันเดียวกันข้ามกล้องหรือค้น near-duplicate ทางภาพครบทุกภาพ
'''
(READY/'README_TH.md').write_text(text,encoding='utf-8')
notice='> อัปเดตล่าสุด: ล็อต Copy ถูกย้ายเป็น `classification_ready/train`, `classification_ready/valid`, `classification_ready/test` แล้ว โดยคง split เดิม (val เปลี่ยนชื่อเป็น valid) ใช้ `classification_ready/manifest.csv` สำหรับส่งทีม ดู `classification_ready/README_TH.md` รายงานด้านล่างบันทึกการตรวจและชื่อโฟลเดอร์ในช่วงก่อนจัดล็อตพร้อมส่ง\n\n'
for n in ['COPY_REVIEW_REPORT_TH.md','CLIP_GROUP_LAYOUT_TH.md']:
 p=OUT/n
 if p.exists():p.write_text(notice+p.read_text(encoding='utf-8'),encoding='utf-8')
print('READY_SPLITS',dict(counts),'TOTAL',len(current),flush=True)
