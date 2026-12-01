import csv,json,re,random,collections,os,shutil
from pathlib import Path
ROOT=(Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5').resolve();READY=ROOT/'classification_ready';OUT=ROOT/'classification_copy_review';PARENTS={}
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rr):
 tmp=p.with_suffix(p.suffix+'.tmp')
 with open(tmp,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 os.replace(tmp,p)
def safe(rel):
 p=Path(rel);key=p.parent.as_posix()
 if key not in PARENTS:
  parent=(READY/p.parent).resolve();parent.relative_to(READY);PARENTS[key]=parent
 return PARENTS[key]/p.name
families={
 'aic_location_01':{'cameras':[1,2,3,10,11,12,13],'split':'valid','basis':'Conservative grouping of highway/divided-road scenes; camera 1/2/3 and camera 10/11/12/13 suspected connected road families; grouped together as a precaution, not GPS-confirmed one intersection.'},
 'aic_location_02':{'cameras':[4,5,6,7],'split':'train','basis':'Strong overlapping intersection evidence for cameras 4/5/6; camera 7 included conservatively as a possibly related approach/corridor.'},
 'aic_location_03':{'cameras':[8,9,14,15,16,17,18,19,20],'split':'test','basis':'Conservative grouping of urban street/intersection scenes, including suspected camera 16/17 overlap. Whole urban family held together; not a claim that every camera is one exact location.'}}
camera_group={f'cam_{n}':g for g,d in families.items() for n in d['cameras']};assert len(camera_group)==20
ledger=OUT/'LOCATION_RESPLIT_IMAGE_MOVES.csv';assert not ledger.exists(),'Existing migration; reconcile before rerun'
rows=read(READY/'manifest.csv');assert len(rows)==220712 and len({r['content_sha256'] for r in rows})==len(rows)
coco=collections.defaultdict(list)
for r in rows:
 if r['source']=='coco':
  m=re.search(r'(?:train|val)2017_(\d+)_\d+',r['previous_path']);assert m,r;coco[str(int(m.group(1)))].append(r)
ids=sorted(coco,key=int);random.Random(20261017).shuffle(ids);n_coco=sum(map(len,coco.values()));acc=0;coco_split={}
for image_id in ids:
 split='train' if acc<n_coco*.8 else 'valid' if acc<n_coco*.9 else 'test'
 coco_split[image_id]=split;acc+=len(coco[image_id])
plan=[];newrows=[];cameramoves=[]
for r in rows:
 r=dict(r);old=r['path'];oldsplit=r['split'];parts=list(Path(old).parts)
 assert parts[0]==r['source'] and parts[1]==oldsplit
 if r['source']=='aic21':
  group=camera_group[r['camera_id']];split=families[group]['split'];location=group
 else:
  image_id=str(int(re.search(r'(?:train|val)2017_(\d+)_\d+',r['previous_path']).group(1)));split=coco_split[image_id];group='coco_image:'+image_id;location=''
 parts[1]=split;new='/'.join(parts)
 r.update(path=new,split=split,previous_split_before_location_resplit=oldsplit,previous_leakage_group=r['leakage_group'],leakage_group=group,split_group=group,location_group=location)
 newrows.append(r)
 if old!=new:plan.append({'old_path':old,'new_path':new,'old_split':oldsplit,'split':split,'source':r['source'],'camera_id':r['camera_id'],'split_group':group,'sha256':r['content_sha256']})
assert len({r['path'] for r in newrows})==len(newrows)
for cam,group in camera_group.items():
 rr=[r for r in rows if r['camera_id']==cam and r['source']=='aic21'];oldsplit=rr[0]['split'];assert all(r['split']==oldsplit for r in rr)
 split=families[group]['split']
 if oldsplit!=split:cameramoves.append({'old_folder':f'aic21/{oldsplit}/{cam}','new_folder':f'aic21/{split}/{cam}','camera_id':cam,'location_group':group})
for p in cameramoves:
 src=safe(p['old_folder']).resolve();dst=safe(p['new_folder']).resolve();src.relative_to(READY);dst.relative_to(READY);assert src.is_dir() and not dst.exists(),p
coco_moves=[p for p in plan if p['source']=='coco']
for p in coco_moves:assert safe(p['old_path']).is_file() and not safe(p['new_path']).exists(),p
snapshot=OUT/'metadata_before_location_resplit';snapshot.mkdir(exist_ok=True)
outnames=['CLASSIFICATION_COPY_MANIFEST.csv','VISUALLY_VERIFIED_FIRST_BATCH.csv','CLASS_EXAMPLES_INDEX.csv','AIC21_CLASS_EXAMPLES_INDEX.csv','READY_EXAMPLES_INDEX.csv','AIC21_CLIP_GROUPS.csv','AIC21_CAMERA_GROUPS.csv','EXPORT_LAYOUT.json','LEAKAGE_RECHECK_SUMMARY.json','LEAKAGE_RECHECK_TH.md']
for base,names,prefix in [(OUT,outnames,'audit_'),(READY,['manifest.csv','visually_reviewed_subset.csv','camera_groups.csv','clip_groups.csv','README_TH.md','SCENE_SPLIT_RISK_TH.md'],'ready_')]:
 for name in names:
  if (base/name).exists():shutil.copy2(base/name,snapshot/(prefix+name))
for source in ['aic21','coco']:
 for name in ['manifest.csv','visually_reviewed_subset.csv','README_TH.md']:
  if (READY/source/name).exists():shutil.copy2(READY/source/name,snapshot/(source+'_'+name))
write(ledger,plan);write(OUT/'LOCATION_RESPLIT_CAMERA_MOVES.csv',cameramoves)
print('RESPLIT_PLAN',len(plan),'images changing split;',len(cameramoves),'camera dirs;',len(coco_moves),'COCO files',flush=True)
for p in cameramoves:
 src=safe(p['old_folder']);dst=safe(p['new_folder']);dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst)
for folder in {Path(p['new_path']).parent.as_posix() for p in coco_moves}:safe(folder+'/placeholder').parent.mkdir(parents=True,exist_ok=True)
for i,p in enumerate(coco_moves,1):
 src=safe(p['old_path']);dst=safe(p['new_path']);assert not dst.exists();src.rename(dst)
 if i%5000==0:print('COCO_MOVED',i,len(coco_moves),flush=True)
byhash={r['content_sha256']:r for r in newrows};mapping={p['old_path']:p['new_path'] for p in plan}
write(READY/'manifest.csv',newrows)
auditrows=[dict(r,path='classification_ready/'+r['path']) for r in newrows];write(OUT/'CLASSIFICATION_COPY_MANIFEST.csv',auditrows)
def refresh(rr,audit=False,source_relative=False):
 result=[]
 for r in rr:
  h=r.get('content_sha256') or r.get('sha256');m=byhash[h];r=dict(r)
  path=m['path']
  if source_relative:path=path.removeprefix(m['source']+'/')
  elif audit:path='classification_ready/'+path
  r.update(path=path,split=m['split'],split_group=m['split_group'],location_group=m['location_group'])
  if 'leakage_group' in r:r['leakage_group']=m['leakage_group']
  result.append(r)
 return result
subset=refresh(read(READY/'visually_reviewed_subset.csv'));write(READY/'visually_reviewed_subset.csv',subset);write(OUT/'VISUALLY_VERIFIED_FIRST_BATCH.csv',[dict(r,path='classification_ready/'+r['path']) for r in subset])
for name in ['CLASS_EXAMPLES_INDEX.csv','AIC21_CLASS_EXAMPLES_INDEX.csv','READY_EXAMPLES_INDEX.csv']:
 p=OUT/name
 if p.exists():write(p,refresh(read(p),audit=name!='READY_EXAMPLES_INDEX.csv'))
for source in ['aic21','coco']:
 for name,rr in [('manifest.csv',newrows),('visually_reviewed_subset.csv',subset)]:write(READY/source/name,[dict(r,path=r['path'].removeprefix(source+'/')) for r in rr if r['source']==source])
camera_rows=read(READY/'camera_groups.csv')
for r in camera_rows:
 g=camera_group[r['camera_id']];r.update(split=families[g]['split'],folder=f'aic21/{families[g]["split"]}/{r["camera_id"]}',location_group=g)
write(READY/'camera_groups.csv',camera_rows);write(OUT/'AIC21_CAMERA_GROUPS.csv',[dict(r,folder='classification_ready/'+r['folder']) for r in camera_rows])
cliprows=read(READY/'clip_groups.csv')
for r in cliprows:
 cam=re.match(r'(cam_\d+)',r['source_video']).group(1);g=camera_group[cam];r.update(split=families[g]['split'],folder=f'aic21/{families[g]["split"]}/{cam}',location_group=g)
write(READY/'clip_groups.csv',cliprows);write(OUT/'AIC21_CLIP_GROUPS.csv',[dict(r,folder='classification_ready/'+r['folder']) for r in cliprows])
locations=[]
for g,d in families.items():
 rr=[r for r in newrows if r['location_group']==g];counts=collections.Counter(r['class_name'] for r in rr)
 locations.append({'location_group':g,'split':d['split'],'cameras':' | '.join(f'cam_{i}' for i in d['cameras']),'images':len(rr),'grouping_basis':d['basis'],**{c:counts[c] for c in ['car','truck','bus','motorcycle','bicycle']}})
write(READY/'location_groups.csv',locations);write(OUT/'AIC21_LOCATION_GROUPS.csv',locations)
counts=collections.Counter(r['split'] for r in newrows);source_counts=collections.Counter((r['source'],r['split']) for r in newrows);classes=collections.Counter((r['split'],r['class_name']) for r in newrows)
assert all(classes[s,c]>0 for s in ['train','valid','test'] for c in ['car','truck','bus','motorcycle','bicycle'])
summary={'images':len(newrows),'by_split':dict(counts),'by_source_split':{'/'.join(k):v for k,v in source_counts.items()},'by_split_class':{'/'.join(k):v for k,v in classes.items()},'aic_location_groups':locations,'seed':20261017,'coco_original_image_groups':len(coco),'images_changing_split':len(plan),'coco_original_official_split_preserved':False,'image_bytes_or_classes_changed':False,'verification':'pending hash/inventory/group audit'}
(OUT/'LOCATION_RESPLIT_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
p=OUT/'EXPORT_LAYOUT.json';layout=json.loads(p.read_text(encoding='utf-8'));layout.update(grouping_unit='location_group (AIC21) / original_image_id (COCO)',split_assignment_changed=True,split_version='location_group_resplit_20261017',location_groups='classification_ready/location_groups.csv');p.write_text(json.dumps(layout,indent=2),encoding='utf-8')
p=OUT/'COPY_FINAL_SUMMARY.json';s=json.loads(p.read_text());s.update(by_split=dict(counts),no_split_changes=False,split_version=layout['split_version'],known_scene_overlap_groups_kept_together=True);p.write_text(json.dumps(s,indent=2),encoding='utf-8')
table='\n'.join(f'| {source} | {source_counts[source,"train"]:,} | {source_counts[source,"valid"]:,} | {source_counts[source,"test"]:,} |' for source in ['aic21','coco'])
text=f'''# Classification dataset — แบ่งใหม่ตามกลุ่มสถานที่

```
classification_ready/
  aic21/{{train,valid,test}}/<กล้อง>/<class>/<รูป>
  coco/{{train,valid,test}}/<class>/<รูป>
```

| Source | train | valid | test |
|---|---:|---:|---:|
{table}

รวม {len(newrows):,} ภาพ คงรูปและ class เดิมทั้งหมด กระบะ = truck, minivan = car

## กลุ่ม AIC21 ที่แบ่งใหม่

- train: cam_4/5/6/7 (รวมฉากทับซ้อน 4/5/6 และรวม 7 เผื่อเป็นแนวถนนที่เกี่ยวข้อง)
- valid: cam_1/2/3/10/11/12/13 (รวมกลุ่มถนนใหญ่แบบเผื่อความเสี่ยง ไม่ได้ยืนยันว่าเป็นแยกเดียวกันทั้งหมด)
- test: cam_8/9/14/15/16/17/18/19/20 (รวมกลุ่มถนนเมืองแบบเผื่อความเสี่ยง รวมคู่ 16/17)

location_groups.csv บันทึกกลุ่มและเหตุผล รายการกล้องอยู่ camera_groups.csv ทุกคลิปของกล้องเดียวกันรวม dawn/rain/snow อยู่กับกลุ่มสถานที่นั้น ห้ามสุ่มรูปจากกลุ่มเดียวกันข้ามชุด การรวม 3 กลุ่มใหญ่เป็นวิธีเผื่อความเสี่ยงเมื่อยังไม่มี GPS/แผนที่ยืนยัน ไม่ใช่หลักฐานว่าสมาชิกทุกกล้องอยู่แยกเดียวกัน

COCO แบ่งใหม่ใกล้ 80/10/10 ด้วย seed 20261017 โดยเก็บทุก crop จาก original image ID เดียวกันไว้ด้วยกัน ชุดนี้ไม่คง official train2017/val2017 เป็น split ประเมินอีกแล้ว เก็บชื่อภาพ/annotation ต้นทางไว้ใน manifest

รวมทั้งชุด train {counts['train']:,} ({counts['train']/len(newrows)*100:.2f}%), valid {counts['valid']:,} ({counts['valid']/len(newrows)*100:.2f}%), test {counts['test']:,} ({counts['test']/len(newrows)*100:.2f}%) สัดส่วนไม่ตรง 80/10/10 เพราะไม่ตัดกลุ่มสถานที่ออกจากกัน

## โหลดข้อมูล

manifest.csv ที่รากใช้ path relative ต่อ classification_ready; manifest.csv ใน aic21/coco ใช้ path relative ต่อ source นั้น class_name เป็น label, camera_id/source_video/source_frame ระบุที่มา, location_group/split_group เป็นกลุ่มสำหรับการแบ่งชุด ข้อมูล split ก่อนแบ่งใหม่อยู่ previous_split_before_location_resplit

AIC21 โหลดด้วย manifest หรืออ่าน class ภายในแต่ละกล้อง; COCO ชั้นแรกภายใน split เป็น class visually_reviewed_subset.csv คือ subset ที่เปิดตรวจภาพแล้ว ไม่ใช่การรับรอง label ทั้งล็อต ใช้ test สำหรับประเมินหลังพัฒนาและดูผลแยก source/class

## ผลการป้องกัน leakage

คู่ฉากทับซ้อนที่พบและกลุ่มที่เผื่อไว้ย้ายอยู่ split เดียวกันแล้ว ต้องอ่านผล audit ล่าสุดใน ../classification_copy_review/LEAKAGE_RECHECK_TH.md ยังไม่ได้ทำ vehicle re-identification ข้ามทั้งชุดหรือยืนยันตำแหน่งกล้องด้วย GPS จึงไม่รับรองว่าไม่มีรถคันเดียวกันข้ามกลุ่มที่ยังไม่รู้จัก

ภาพกำกวม/ใช้ไม่ได้/ซ้ำที่เคยแยกออกอยู่ ../classification_copy_review/held_out ไม่อยู่ในล็อตนี้ บันทึกการย้ายและ metadata ก่อนแบ่งใหม่อยู่ classification_copy_review/LOCATION_RESPLIT_* และ metadata_before_location_resplit
'''
(READY/'README_TH.md').write_text(text,encoding='utf-8')
for source in ['aic21','coco']:(READY/source/'README_TH.md').write_text(f'# {source}\n\nแบ่ง train/valid/test ใหม่แล้ว ดู ../README_TH.md สำหรับจำนวนและกติกาการแบ่ง โหลดด้วย manifest.csv ในโฟลเดอร์นี้ (path relative ต่อ {source}) กระบะ = truck, minivan = car\n',encoding='utf-8')
(READY/'SCENE_SPLIT_RISK_TH.md').write_text('# อัปเดต: รวมกลุ่มฉากและแบ่งใหม่แล้ว\n\ncam_4/5/6/7 อยู่ train ทั้งหมด; คู่ cam_16/17 รวมกับกลุ่มถนนเมืองอยู่ test ทั้งหมด กลุ่มอื่นที่ยังสงสัยรวมแบบเผื่อไว้ด้วย ดู location_groups.csv และ README_TH.md\n\nความเสี่ยงข้าม split ของกลุ่มที่ระบุได้รับการแก้ไขแล้ว ยังไม่ใช่การรับรอง vehicle identity ข้ามทุกสถานที่ เพราะไม่มี GPS/track ID ยืนยันทั้งชุด รายงานฉากก่อนแบ่งใหม่เก็บใน classification_copy_review/camera_scene_review และ metadata_before_location_resplit\n',encoding='utf-8')
notice='> แบ่ง train/valid/test ใหม่ตาม location_group แล้ว ชื่อ split ในรายงานเดิมด้านล่างเป็นประวัติก่อนแบ่งใหม่ ใช้ classification_ready/README_TH.md และ location_groups.csv ฉบับล่าสุด\n\n'
for name in ['COPY_REVIEW_REPORT_TH.md','CLIP_GROUP_LAYOUT_TH.md']:
 p=OUT/name
 if p.exists():p.write_text(notice+p.read_text(encoding='utf-8'),encoding='utf-8')
print('RESPLIT_COMPLETE',json.dumps({'by_split':dict(counts),'by_source_split':summary['by_source_split']}),flush=True)
