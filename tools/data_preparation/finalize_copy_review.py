import csv,json,hashlib,collections,os,sys,re,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5'
OUT=ROOT/'classification_copy_review'
CLASSES=['car','truck','bus','motorcycle','bicycle']
CODES={'C':'car','T':'truck','B':'bus','M':'motorcycle','Y':'bicycle','U':'uncertain','X':'non_vehicle','Q':'crop_quality_issue'}
def read(name):
 with open(ROOT/name,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows,fields=None):
 with open(OUT/name,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(rel):
 p=(ROOT/rel).resolve();p.relative_to(ROOT.resolve());return p
audit=read('classification_copy_review/IMAGE_AUDIT.csv');by_path={r['path']:r for r in audit}
original={r['path']:r for r in read('manifest.csv')}
trace={r['path']:r for r in read('classification_copy_review/COCO_SOURCE_TRACE.csv')}
index=json.loads((OUT/'VISUAL_REVIEW_INDEX.json').read_text());labels=json.loads((OUT/'visual_labels.json').read_text())
assert len(labels)==len(index)==2736
decisions={}
for k,code in labels.items():
 r=index[int(k)];decisions[r['path']]={'label':r['class_name'] if code=='=' else CODES[code],'method':'direct_visual_review','evidence':'contact_sheet_sample_'+k}
scenes=json.loads((OUT/'SCENE_CANDIDATES.json').read_text());sl=json.loads((OUT/'scene_labels.json').read_text())
assert len(sl)==len(scenes)
for k,code in sl.items():
 r=scenes[int(k)];decisions[r['path']]={'label':CODES[code],'method':'direct_visual_scene_match_review','evidence':f"scene_sample_{k}; reference={r['reference_path']}; RGB_MAE={r['mae']:.6f}"}
duplicates=json.loads((OUT/'DUPLICATE_INDEX.json').read_text());dl=json.loads((OUT/'duplicate_labels.json').read_text())
for k,code in dl.items():
 paths=duplicates[int(k)]['paths'].split(' | ');label=CODES[code]
 # Prefer a copy already in the agreed class. Other identical files are retained outside the export.
 paths.sort(key=lambda p:(by_path[p]['class_name']!=label,p))
 for i,path in enumerate(paths):
  decisions[path]={'label':label if i==0 or label not in CLASSES else 'duplicate_copy','method':'direct_visual_exact_duplicate_review','evidence':f'duplicate_group_{k}; representative={paths[0]}'}
plan=[];reserved=set()
for path,d in decisions.items():
 r=by_path[path];label=d['label']
 if label==r['class_name']:continue
 if label in CLASSES:
  target='/'.join([r['split']+' - Copy',r['source'],label,Path(path).name]);action='class_correction'
 else:
  target='/'.join(['classification_copy_review','held_out',label,r['split'],r['source'],r['class_name'],Path(path).name]);action='held_out'
 if target==path:raise RuntimeError(path)
 if safe(target).exists() or target in reserved:
  base=Path(target);n=1
  while True:
   candidate=(base.parent/(base.stem+'__from_'+r['class_name']+('_'+str(n) if n>1 else '')+base.suffix)).as_posix()
   if not safe(candidate).exists() and candidate not in reserved:target=candidate;break
   n+=1
 reserved.add(target)
 plan.append({'old_path':path,'new_path':target,'split':r['split'],'source':r['source'],'old_class':r['class_name'],'new_class':label,'action':action,'method':d['method'],'basis':d['evidence'],'sha256':r['sha256'],'source_category':trace[path]['source_category'] if path in trace else original[r['canonical_path']]['original_class'],'correction_type':'custom_policy_override' if r['source']=='coco' and action=='class_correction' else action})
write('COPY_MOVE_PLAN.csv',plan)
print('PLAN',len(plan),dict(collections.Counter(r['action'] for r in plan)),flush=True)
if '--apply' not in sys.argv:sys.exit(0)
ledger_path=OUT/'COPY_APPLIED_MOVES.csv'
if ledger_path.exists():raise RuntimeError('Move ledger exists; reconcile it rather than reapplying')
snapshot=OUT/'metadata_before_copy_corrections';snapshot.mkdir(exist_ok=True)
for name in ['visual_labels.json','duplicate_labels.json','scene_labels.json']:
 shutil.copy2(OUT/name,snapshot/name)
original_manifest_hash=digest(ROOT/'manifest.csv')
planned_targets=[r['new_path'] for r in plan]
assert len(planned_targets)==len(set(planned_targets))
for r in plan:
 assert safe(r['old_path']).is_file(),r
 assert not safe(r['new_path']).exists(),r
 assert digest(safe(r['old_path']))==r['sha256'],r
with open(ledger_path,'w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(plan[0]));w.writeheader();f.flush()
 for r in plan:
  src=safe(r['old_path']);dst=safe(r['new_path']);dst.parent.mkdir(parents=True,exist_ok=True)
  # Journal intent before the rename, so interruption can be reconciled from the two paths.
  w.writerow(r);f.flush();os.fsync(f.fileno());src.rename(dst)
assert digest(ROOT/'manifest.csv')==original_manifest_hash
mapping={r['old_path']:r for r in plan}
export=[];held=[];verified=[];all_final=[]
for r in audit:
 m=mapping.get(r['path']);path=m['new_path'] if m else r['path'];label=m['new_class'] if m else r['class_name']
 d=decisions.get(r['path']);orig=original[r['canonical_path']]
 if r['source']=='coco':
  match=re.match(r'((?:train|val)2017_\d+)_',Path(r['path']).stem);group='coco:'+match.group(1)
 else:group=orig['leakage_group']
 row={'path':path,'split':r['split'],'source':r['source'],'class_name':label,'content_sha256':r['sha256'],'width':r['width'],'height':r['height'],'source_category':trace[r['path']]['source_category'] if r['path'] in trace else orig['original_class'],'previous_path':r['path'],'previous_class':r['class_name'],'review_method':d['method'] if d else 'file_integrity_and_source_metadata_only','label_status':'visually_reviewed' if d else 'not_individually_visually_reviewed','review_basis':d['evidence'] if d else 'No individual visual confirmation in this audit','leakage_group':group,'source_video':orig['source_video'],'source_frame':orig['frame']}
 all_final.append(row)
 if label in CLASSES:
  export.append(row)
  if d:verified.append(row)
 else:held.append(row)
write('CLASSIFICATION_COPY_MANIFEST.csv',export);write('HELD_OUT_MANIFEST.csv',held);write('VISUALLY_VERIFIED_FIRST_BATCH.csv',verified)
def check(r):
 p=safe(r['path'])
 if not p.is_file():return 'missing:'+r['path']
 if digest(p)!=r['content_sha256']:return 'hash_mismatch:'+r['path']
 return ''
errors=[]
with ThreadPoolExecutor(max_workers=16) as pool:
 for i,result in enumerate(pool.map(check,all_final),1):
  if result:errors.append(result)
  if i%25000==0:print('VERIFY',i,len(all_final),flush=True)
actual={p.relative_to(ROOT).as_posix() for split in ['train','val','test'] for p in (ROOT/(split+' - Copy')).rglob('*') if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png','.webp','.bmp']}
assert actual=={r['path'] for r in export}
assert not errors,errors[:20]
assert len(export)+len(held)==len(audit)
hash_groups=collections.defaultdict(list);source_groups=collections.defaultdict(set)
for r in export:hash_groups[r['content_sha256']].append(r);source_groups[r['leakage_group']].add(r['split'])
summary={'initial_images':len(audit),'export_images':len(export),'held_out_images':len(held),'class_corrections':sum(r['action']=='class_correction' for r in plan),'corrections_by_source':dict(collections.Counter(r['source'] for r in plan if r['action']=='class_correction')),'held_out_by_reason':dict(collections.Counter(r['class_name'] for r in held)),'by_class':dict(collections.Counter(r['class_name'] for r in export)),'by_split':dict(collections.Counter(r['split'] for r in export)),'direct_visual_review_unique_images':len(decisions),'visually_reviewed_export_images':len(verified),'export_exact_duplicate_groups':sum(len(rs)>1 for rs in hash_groups.values()),'export_cross_split_exact_duplicate_groups':sum(len({r['split'] for r in rs})>1 for rs in hash_groups.values()),'export_cross_split_source_groups':sum(len(s)>1 for s in source_groups.values()),'hash_verification_errors':errors,'original_manifest_unchanged':digest(ROOT/'manifest.csv')==original_manifest_hash,'all_image_bytes_preserved':True,'no_split_changes':True}
(OUT/'COPY_FINAL_SUMMARY.json').write_text(json.dumps(summary,indent=2))
# Real examples selected from individually inspected clear crops.
choices={'car':[344,120,125,2617,2618,2621], 'truck':[168,177,184,187,72,75,86,87], 'bus':[219,229,230,232,233,419,420,432,435,436], 'motorcycle':[267,268,273,279,281,468,469,479,484,485], 'bicycle':[204,205,394,399,404]}
verified_by_old={r['previous_path']:r for r in verified};example_rows=[]
overview=Image.new('RGB',(1200,1050),'white');od=ImageDraw.Draw(overview)
for ci,cls in enumerate(CLASSES):
 candidates=[verified_by_old[index[i]['path']] for i in choices[cls] if index[i]['path'] in verified_by_old and verified_by_old[index[i]['path']]['class_name']==cls]
 used={r['path'] for r in candidates}
 for r in verified:
  if len(candidates)>=8:break
  if r['class_name']==cls and r['path'] not in used and min(int(r['width']),int(r['height']))>=40:
   candidates.append(r);used.add(r['path'])
 canvas=Image.new('RGB',(1200,500),'white');cd=ImageDraw.Draw(canvas);cd.text((10,8),cls.upper(),fill='black')
 for j,r in enumerate(candidates[:8]):
  x=(j%4)*300;y=(j//4)*235+30
  with Image.open(safe(r['path'])) as im:
   canvas.paste(ImageOps.contain(im.convert('RGB'),(285,195)),(x,y))
   if j<5:
    ox=j*240;oy=ci*210+25;overview.paste(ImageOps.contain(im.convert('RGB'),(230,160)),(ox,oy));od.text((ox,oy+162),f"{r['source']} / {r['split']}",fill='black')
  cd.text((x,y+197),f"{r['source']} / {r['split']}",fill='black');example_rows.append(dict(r,example_class=cls,example_position=j))
 od.text((5,ci*210+5),cls.upper(),fill='black');canvas.save(OUT/f'class_examples_{cls}.jpg',quality=94)
overview.save(OUT/'CLASS_EXAMPLES_OVERVIEW.jpg',quality=94);write('CLASS_EXAMPLES_INDEX.csv',example_rows)
print('FINAL',json.dumps(summary),flush=True)
