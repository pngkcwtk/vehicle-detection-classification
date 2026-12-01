import csv,json,re,collections,os,shutil
from pathlib import Path
ROOT=(Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5').resolve()
READY=ROOT/'classification_ready';OUT=ROOT/'classification_copy_review'
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 tmp=p.with_suffix(p.suffix+'.tmp')
 with open(tmp,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def safe(rel):
 p=(ROOT/rel).resolve();p.relative_to(ROOT);return p
rows=read(READY/'manifest.csv');clips=collections.defaultdict(list);cameras=collections.defaultdict(list)
for r in rows:
 if r['source']!='aic21':continue
 clip=Path(r['source_video']).stem;match=re.fullmatch(r'(cam_\d+)(?:_(?:dawn|rain|snow))?',clip);assert match,clip
 camera=match.group(1);clips[(r['split'],clip,camera)].append(r);cameras[camera].append(r)
assert len(clips)==31 and len(cameras)==20
assert all(len({r['split'] for r in rr})==1 for rr in cameras.values()),'Camera crosses splits; resolve before grouping'
ledger=OUT/'READY_CAMERA_DIRECTORY_MOVES.csv';assert not ledger.exists(),'Grouping ledger exists; reconcile before reapplying'
stage='classification_ready/.camera_group_staging';assert not safe(stage).exists()
plans=[]
for split,clip,camera in sorted(clips):
 old=f'classification_ready/{split}/aic21/{clip}';intermediate=f'{stage}/{split}/{clip}';new=f'classification_ready/{split}/aic21/{camera}/{clip}'
 assert safe(old).is_dir() and not safe(new).exists()
 plans.append({'old_folder':old,'staging_folder':intermediate,'new_folder':new,'split':split,'camera_id':camera,'source_video':clip+'.mp4'})
snapshot=OUT/'metadata_before_camera_grouping';snapshot.mkdir(exist_ok=True)
outnames=['CLASSIFICATION_COPY_MANIFEST.csv','VISUALLY_VERIFIED_FIRST_BATCH.csv','CLASS_EXAMPLES_INDEX.csv','AIC21_CLASS_EXAMPLES_INDEX.csv','AIC21_CLIP_GROUPS.csv','READY_EXAMPLES_INDEX.csv','EXPORT_LAYOUT.json','LEAKAGE_RECHECK_SUMMARY.json','LEAKAGE_RECHECK_TH.md']
readynames=['manifest.csv','visually_reviewed_subset.csv','clip_groups.csv','README_TH.md']
for n in outnames:
 if (OUT/n).exists():shutil.copy2(OUT/n,snapshot/('audit_'+n))
for n in readynames:
 if (READY/n).exists():shutil.copy2(READY/n,snapshot/('ready_'+n))
write(ledger,plans)
# Stage every clip before creating camera parents: cam_4 is both a clip name and a camera name.
for p in plans:
 src=safe(p['old_folder']);dst=safe(p['staging_folder']);dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst)
for p in plans:
 src=safe(p['staging_folder']);dst=safe(p['new_folder']);dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst)
for split in ['train','valid','test']:
 p=safe(stage+'/'+split)
 if p.exists():assert not any(p.iterdir());p.rmdir()
p=safe(stage);assert not any(p.iterdir());p.rmdir()
def updated(path):
 full=path.startswith('classification_ready/');prefix='classification_ready/' if full else ''
 for p in plans:
  old=p['old_folder'] if full else p['old_folder'].removeprefix('classification_ready/')
  new=p['new_folder'] if full else p['new_folder'].removeprefix('classification_ready/')
  if path==old or path.startswith(old+'/'):return new+path[len(old):]
 return path
for base,names in [(OUT,outnames),(READY,readynames)]:
 for n in names:
  if not n.endswith('.csv') or not (base/n).exists():continue
  rr=read(base/n)
  for r in rr:
   for field in ['path','folder']:
    if field in r:r[field]=updated(r[field])
   video=r.get('source_video','')
   if 'source' in r or video:r['camera_id']=re.match(r'(cam_\d+)',video).group(1) if video else ''
  write(base/n,rr)
camera_rows=[]
for camera,rr in sorted(cameras.items(),key=lambda x:int(x[0].split('_')[1])):
 split=rr[0]['split'];counts=collections.Counter(r['class_name'] for r in rr)
 camera_rows.append({'camera_id':camera,'split':split,'folder':f'{split}/aic21/{camera}','clips':' | '.join(sorted({r['source_video'] for r in rr})),'images':len(rr),**{c:counts[c] for c in ['car','truck','bus','motorcycle','bicycle']}})
write(READY/'camera_groups.csv',camera_rows)
write(OUT/'AIC21_CAMERA_GROUPS.csv',[dict(r,folder='classification_ready/'+r['folder']) for r in camera_rows])
p=OUT/'EXPORT_LAYOUT.json';layout=json.loads(p.read_text(encoding='utf-8'));layout.update(aic21_layout='<split>/aic21/<camera_id>/<clip>/<class>/<image>',grouping_unit='camera_id',camera_groups='classification_ready/camera_groups.csv');p.write_text(json.dumps(layout,indent=2),encoding='utf-8')
p=READY/'README_TH.md';text=p.read_text(encoding='utf-8').replace('aic21/<ชื่อคลิป>/<class>/<รูป>','aic21/<กล้อง>/<ชื่อคลิป>/<class>/<รูป>');text+='\n\n## รวมคลิปตามกล้อง\n\nเพิ่มชั้นโฟลเดอร์กล้องแล้ว เช่น train/aic21/cam_4/cam_4_dawn/car/ รูปจาก cam_4, cam_4_dawn และ cam_4_rain อยู่ใต้ cam_4 และอยู่ split เดียวกันทั้งหมด รวม 20 กล้อง / 31 คลิป โดยไม่เปลี่ยน split หรือ class\n\nใช้ camera_groups.csv ดูรายชื่อกล้อง คลิป และจำนวนภาพ และใช้ camera_id ใน manifest สำหรับ group split หากแบ่งข้อมูลใหม่ อย่าใช้ ImageFolder ที่โฟลเดอร์กล้องโดยตรง เพราะชั้นแรกเป็นคลิป\n\nการรวมกล้องไม่ยืนยันว่าเป็นคนละคันเมื่อรถปรากฏข้ามกล้อง; ผลตรวจครอบคลุมภาพเหมือนกันทุกไบต์และกลุ่มต้นทางข้ามชุดเท่านั้น\n';p.write_text(text,encoding='utf-8')
notice='> โครงสร้างล่าสุด: `classification_ready/<split>/aic21/<camera_id>/<ชื่อคลิป>/<class>/<รูป>` รวมทุกคลิปของกล้องเดียวกันไว้ด้วยกัน ใช้ manifest ล่าสุดและ camera_groups.csv ใน classification_ready\n\n'
for n in ['COPY_REVIEW_REPORT_TH.md','CLIP_GROUP_LAYOUT_TH.md']:
 p=OUT/n
 if p.exists():p.write_text(notice+p.read_text(encoding='utf-8'),encoding='utf-8')
summary={'cameras':len(cameras),'clips':len(clips),'aic21_images':sum(len(rr) for rr in cameras.values()),'split_assignment_changed':False,'layout':layout['aic21_layout'],'verification':'pending post-move hash and group recheck'}
(OUT/'CAMERA_GROUP_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('CAMERA_GROUPING_COMPLETE',json.dumps(summary),flush=True)
