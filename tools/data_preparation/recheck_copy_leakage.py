import csv,json,re,hashlib,collections,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5'
OUT=ROOT/'classification_copy_review'
with open(OUT/'CLASSIFICATION_COPY_MANIFEST.csv',encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
expected={r['path']:r for r in rows}
layout_path=OUT/'EXPORT_LAYOUT.json'
layout=json.loads(layout_path.read_text(encoding='utf-8')) if layout_path.exists() else {}
folders=layout.get('folders',{s:s+' - Copy' for s in ['train','val','test']})
actual={p.relative_to(ROOT).as_posix():p for folder in folders.values() for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp','.webp']}
groups={k:collections.defaultdict(list) for k in ['sha256','source_video','source_frame','camera_id','coco_image_id','manifest_leakage_group','location_group','split_group']}
location_map={}
location_path=ROOT/'classification_ready/location_groups.csv'
if location_path.exists():
 with open(location_path,encoding='utf-8-sig',newline='') as f:
  for rr in csv.DictReader(f):
   for cam in rr['cameras'].split(' | '):location_map[cam]=(rr['location_group'],rr['split'])
errors=[];start=time.time()
def check(item):
 path,p=item
 try:return path,hashlib.sha256(p.read_bytes()).hexdigest(),''
 except Exception as e:return path,'',str(e)
with ThreadPoolExecutor(max_workers=16) as pool:
 for i,(path,h,error) in enumerate(pool.map(check,actual.items()),1):
  if error:errors.append({'path':path,'error':error})
  r=expected.get(path)
  if not r:continue
  if h!=r['content_sha256']:errors.append({'path':path,'error':'hash differs from manifest'})
  try:
   folder_key=r['source']+'/'+r['split'] if layout.get('source_first') else r['split']
   parts=Path(path).relative_to(Path(folders[folder_key])).parts
   if layout.get('source_first'):parts=(r['source'],)+parts
  except (ValueError,KeyError):errors.append({'path':path,'error':'split folder mismatch'});continue
  class_part=(3 if len(parts)==5 else 2 if len(parts)==4 else 1) if r['source']=='aic21' else 1
  if parts[0]!=r['source'] or parts[class_part]!=r['class_name']:errors.append({'path':path,'error':'source/class path mismatch'})
  flat_camera=layout.get('clip_subfolders') is False
  if r['source']=='aic21' and class_part>=2 and not flat_camera and parts[class_part-1]!=Path(r['source_video']).stem:errors.append({'path':path,'error':'clip folder differs from source_video'})
  if r['source']=='aic21' and (class_part==3 or flat_camera):
   match=re.match(r'(cam_\d+)',r['source_video'])
   if not match or parts[1]!=match.group(1) or r.get('camera_id')!=match.group(1):errors.append({'path':path,'error':'camera folder/ID differs from source_video'})
  if h:groups['sha256'][h].append(r)
  for key in ['location_group','split_group']:
   if r.get(key):groups[key][r[key]].append(r)
  if location_map and r['source']=='aic21' and location_map.get(r['camera_id'])!=(r.get('location_group'),r['split']):errors.append({'path':path,'error':'location grouping/assignment mismatch'})
  if r['leakage_group']:groups['manifest_leakage_group'][r['leakage_group']].append(r)
  else:errors.append({'path':path,'error':'missing leakage group'})
  if r['source']=='aic21':
   for key,field in [('source_video','source_video'),('source_frame','source_frame')]:
    if r[field]:groups[key][r[field]].append(r)
    else:errors.append({'path':path,'error':'missing '+field})
   match=re.search(r'cam_(\d+)',r['source_video'])
   if match:groups['camera_id'][match.group(1)].append(r)
   else:errors.append({'path':path,'error':'cannot derive camera ID'})
  elif r['source']=='coco':
   match=re.search(r'(?:train|val)2017_(\d+)_\d+',r['previous_path'])
   if match:groups['coco_image_id'][str(int(match.group(1)))].append(r)
   else:errors.append({'path':path,'error':'cannot derive COCO image ID'})
  else:errors.append({'path':path,'error':'unknown source'})
  if i%25000==0:print('LEAKAGE_RECHECK',i,len(actual),'seconds',round(time.time()-start),flush=True)
conflicts=[];summary={}
for kind,gg in groups.items():
 cross={k:rs for k,rs in gg.items() if len({r['split'] for r in rs})>1}
 summary[kind]={'groups':len(gg),'cross_split_groups':len(cross),'cross_split_images':sum(len(rs) for rs in cross.values())}
 for key,rs in cross.items():
  for r in rs:conflicts.append({'check':kind,'group':key,'split':r['split'],'path':r['path']})
result={'checked_at_local':time.strftime('%Y-%m-%d %H:%M:%S'),'images_checked':len(actual),'manifest_rows':len(rows),'manifest_duplicate_paths':len(rows)-len(expected),'missing_from_disk':sorted(set(expected)-set(actual)),'unlisted_on_disk':sorted(set(actual)-set(expected)),'errors':errors,'by_split':dict(collections.Counter(r['split'] for r in rows)),'checks':summary,'same_split_exact_duplicate_groups':sum(len(rs)>1 for rs in groups['sha256'].values()),'scope':'Exact byte equality and source/camera grouping only; no cross-camera vehicle re-identification or full perceptual near-duplicate search.'}
if location_map:result['scope']='Exact byte equality, source/camera and declared conservative location groups; no universal vehicle re-identification, GPS validation, or full perceptual near-duplicate search.'
(OUT/'LEAKAGE_RECHECK_SUMMARY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
with open(OUT/'LEAKAGE_RECHECK_CONFLICTS.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=['check','group','split','path']);w.writeheader();w.writerows(conflicts)
lines=['# ตรวจ data leakage ล็อต Copy อีกครั้ง','',f"ตรวจเมื่อ {result['checked_at_local']} (เวลาท้องถิ่น)",f"ตรวจไฟล์จริง {len(actual):,} ภาพ เทียบกับ CLASSIFICATION_COPY_MANIFEST.csv",'', '| รายการตรวจ | กลุ่มข้าม split |','|---|---:|']
names={'sha256':'ภาพเหมือนกันทุกไบต์ (SHA256)','source_video':'วิดีโอต้นทาง AIC21','source_frame':'เฟรมต้นทาง AIC21','camera_id':'กล้อง AIC21 (รวม dawn ของกล้องเดียวกัน)','coco_image_id':'ภาพต้นฉบับ COCO (รวมทุก crop)','manifest_leakage_group':'leakage_group ใน manifest'}
names.update(location_group='กลุ่มสถานที่/กลุ่มที่รวมแบบเผื่อความเสี่ยง AIC21',split_group='กลุ่มสำหรับแบ่งชุดล่าสุด (ทั้งสอง source)')
lines += [f"| {names[k]} | {v['cross_split_groups']:,} |" for k,v in summary.items()]
lines += ['',f"ไฟล์หาย {len(result['missing_from_disk'])}, ไฟล์ไม่อยู่ใน manifest {len(result['unlisted_on_disk'])}, path ซ้ำใน manifest {result['manifest_duplicate_paths']}, hash/metadata/read error {len(errors)}",'', '**ขอบเขต:** ไม่พบ leakage ตามรายการที่เป็นศูนย์ในตารางเท่านั้น ยังไม่ใช่หลักฐานว่าปลอด leakage 100% ไม่ได้ทำ vehicle re-identification ข้ามกล้อง/วิดีโอ หรือค้น near-duplicate ทางภาพครบทั้งชุด รถคันเดียวกันที่ถูกถ่ายต่างกล้อง/ต่างภาพต้นทางจึงยังเป็นความเสี่ยงที่ตรวจไม่ครอบคลุม','', 'ใช้เฉพาะ train - Copy / val - Copy / test - Copy; ห้ามนำ held_out หรือชุดต้นฉบับมารวมใน split อื่นโดยไม่ตรวจใหม่']
(OUT/'LEAKAGE_RECHECK_TH.md').write_text('\n'.join(lines),encoding='utf-8')
if layout_path.exists():
 p=OUT/'LEAKAGE_RECHECK_TH.md';text=p.read_text(encoding='utf-8').replace('train - Copy / val - Copy / test - Copy','classification_ready/train / classification_ready/valid / classification_ready/test');p.write_text(text,encoding='utf-8')
 if layout.get('source_first'):
  text=text.replace('classification_ready/train / classification_ready/valid / classification_ready/test','classification_ready/aic21/{train,valid,test} และ classification_ready/coco/{train,valid,test}');p.write_text(text,encoding='utf-8')
print(json.dumps(result),flush=True)
