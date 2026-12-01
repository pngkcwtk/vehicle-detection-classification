import csv,json,re,collections,time,shutil,os
print('GROUPING_START',flush=True)
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5'
ROOT=ROOT.resolve();PARENTS={}
OUT=ROOT/'classification_copy_review'
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields=None):
 tmp=p.with_suffix(p.suffix+'.tmp')
 with open(tmp,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def safe(rel):
 r=Path(rel);key=r.parent.as_posix()
 if key not in PARENTS:
  parent=(ROOT/r.parent).resolve();parent.relative_to(ROOT);PARENTS[key]=parent
 return PARENTS[key]/r.name
rows=read(OUT/'CLASSIFICATION_COPY_MANIFEST.csv')
print('MANIFEST_READ',len(rows),flush=True)
assert len({r['path'] for r in rows})==len(rows)
plans=[];clips=collections.defaultdict(list);cameras=collections.defaultdict(set)
for r in rows:
 if r['source']!='aic21':continue
 video=r['source_video'];assert re.fullmatch(r'cam_\d+(?:_(?:dawn|rain|snow))?\.mp4',video),video
 clip=Path(video).stem;camera=re.match(r'cam_(\d+)',clip).group(1)
 clips[video].append(r);cameras[camera].add(r['split'])
 old=r['path'];new='/'.join([r['split']+' - Copy','aic21',clip,r['class_name'],Path(old).name])
 assert Path(old).parts[0]==r['split']+' - Copy' and Path(old).parts[1]=='aic21'
 if old!=new:plans.append({'old_path':old,'new_path':new,'split':r['split'],'source_video':video,'class_name':r['class_name'],'sha256':r['content_sha256']})
assert all(len({r['split'] for r in rr})==1 for rr in clips.values()),'Video crosses splits; stop and resolve'
assert all(len(ss)==1 for ss in cameras.values()),'Camera crosses splits; stop and resolve'
assert plans,'No grouping changes required'
assert len({p['new_path'] for p in plans})==len(plans)
ledger=OUT/'COPY_CLIP_GROUP_MOVES.csv'
assert not ledger.exists(),'Grouping ledger already exists; reconcile instead of reapplying'
print('CHECKING_PLAN',len(plans),flush=True)
for pi,p in enumerate(plans,1):
 assert safe(p['old_path']).is_file(),p
 assert not safe(p['new_path']).exists(),p
 if pi%25000==0:print('PLAN_CHECKED',pi,flush=True)
snapshot=OUT/'metadata_before_clip_grouping';snapshot.mkdir(exist_ok=True)
names=['CLASSIFICATION_COPY_MANIFEST.csv','VISUALLY_VERIFIED_FIRST_BATCH.csv','CLASS_EXAMPLES_INDEX.csv','AIC21_CLASS_EXAMPLES_INDEX.csv','LEAKAGE_RECHECK_SUMMARY.json','LEAKAGE_RECHECK_TH.md','COPY_REVIEW_REPORT_TH.md']
for n in names:
 if (OUT/n).exists():shutil.copy2(OUT/n,snapshot/n)
write(ledger,plans)
print('GROUP_PLAN',len(plans),'images',len(clips),'clips',len(cameras),'cameras',flush=True)
for i,p in enumerate(plans,1):
 src=safe(p['old_path']);dst=safe(p['new_path']);dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst)
 if i%10000==0:print('GROUP_MOVED',i,len(plans),flush=True)
mapping={p['old_path']:p['new_path'] for p in plans}
for n in names[:4]:
 p=OUT/n
 if not p.exists():continue
 rr=read(p)
 for r in rr:
  if r['path'] in mapping:r['path']=mapping[r['path']]
 write(p,rr)
clip_rows=[]
for video,rr in sorted(clips.items()):
 counts=collections.Counter(r['class_name'] for r in rr);split=rr[0]['split'];clip=Path(video).stem
 clip_rows.append({'split':split,'source_video':video,'folder':f'{split} - Copy/aic21/{clip}','images':len(rr),**{c:counts[c] for c in ['car','truck','bus','motorcycle','bicycle']}})
write(OUT/'AIC21_CLIP_GROUPS.csv',clip_rows)
# Remove only the old class directories when genuinely empty; never recurse/delete images.
for split in ['train','val','test']:
 for cls in ['car','truck','bus','motorcycle','bicycle']:
  p=safe(f'{split} - Copy/aic21/{cls}')
  if p.is_dir() and not any(p.iterdir()):p.rmdir()
summary={'aic21_images_grouped':len(plans),'clips':len(clips),'cameras':len(cameras),'cross_split_video_groups':0,'cross_split_camera_groups':0,'split_unchanged':True,'layout':'<split> - Copy/aic21/<video_stem>/<class>/<image>','verification':'Run recheck_copy_leakage.py after grouping to validate inventory and hashes'}
(OUT/'COPY_CLIP_GROUP_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
lines=['# โครงสร้างล็อต Copy แยกตามคลิป','', 'AIC21: `<split> - Copy/aic21/<ชื่อคลิป>/<class>/<รูป>`','COCO: `<split> - Copy/coco/<class>/<รูป>`','',f'รวม AIC21 {len(plans):,} ภาพ จาก {len(clips)} คลิป / {len(cameras)} กล้อง','', 'ใช้ source_video ใน manifest เป็นหลักในการจัดกลุ่ม ไม่เดาจากลำดับเลขท้ายชื่อรูป เลขท้ายเป็น crop ID และไม่ใช่ vehicle identity','', 'แต่ละคลิปอยู่ split เดียว และคลิป dawn/rain/snow อยู่ split เดียวกับคลิปอื่นของกล้องเดียวกัน รักษา split เดิมทั้งหมด','', 'ใช้ CLASSIFICATION_COPY_MANIFEST.csv ฉบับล่าสุดโหลดภาพพร้อม class_name อย่าใช้ ImageFolder ที่ aic21 โดยตรง เพราะชั้นแรกเป็นชื่อคลิป','', 'รายการภาพแต่ละคลิปอยู่ AIC21_CLIP_GROUPS.csv; เส้นทางก่อน/หลังอยู่ COPY_CLIP_GROUP_MOVES.csv; manifest และรายการตัวอย่างอัปเดต path แล้ว','', 'การแยกโฟลเดอร์ทำให้ตรวจการแบ่งชุดง่ายขึ้น ส่วนที่กัน leakage คือการไม่แบ่งเฟรมจากคลิป/กล้องเดียวกันข้าม train/val/test เมื่อแบ่งชุดใหม่ต้องใช้ camera ID เป็น group ไม่สุ่มรูปทีละภาพ','', 'ยังไม่รับรองรถคันเดียวกันข้ามกล้อง หรือภาพคล้ายกันจากคนละต้นทาง ต้องตรวจ identity/near-duplicate เพิ่มหากต้องการรับรองประเด็นนั้น','', 'ผล hash และการแบ่งกลุ่มหลังย้าย: ดู LEAKAGE_RECHECK_TH.md']
(OUT/'CLIP_GROUP_LAYOUT_TH.md').write_text('\n'.join(lines),encoding='utf-8')
print('GROUPING_COMPLETE',json.dumps(summary),flush=True)

