import csv,json,os,hashlib,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5';REC=ROOT/'review_records'
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
before=json.loads((REC/'BEFORE_IMAGE_INVENTORY.json').read_text());moves=read(REC/'APPLIED_MOVES.csv');mapping={r['old_path']:r['new_path'] for r in moves}
expected={mapping.get(r['path'],r['path']):r['size'] for r in before};actual={}
for split in ['train','val','test']:
 for dp,ds,fs in os.walk(ROOT/split):
  for fn in fs:
   p=Path(dp)/fn
   if p.suffix.lower() in ['.jpg','.jpeg','.png']:actual[p.relative_to(ROOT).as_posix()]=p.stat().st_size
errors=[]
if expected!=actual:errors.append('Image path/size inventory mismatch')
for r in moves:
 if Path(r['old_path']).parts[:2]!=Path(r['new_path']).parts[:2]:errors.append('Split/source changed: '+r['old_path'])
manifest=read(ROOT/'manifest.csv');by_path={r['path']:r for r in manifest}
if set(by_path)!=set(actual) or len(manifest)!=len(by_path):errors.append('Manifest path coverage/uniqueness mismatch')
def inspect(r):
 p=ROOT/r['path']
 try:
  with open(p,'rb') as f:digest=hashlib.sha256(f.read()).hexdigest()
  return r['path'] if digest!=r['content_sha256'] else None
 except OSError as e:return r['path']+': '+str(e)
bad=[]
with ThreadPoolExecutor(max_workers=8) as pool:
 for i,value in enumerate(pool.map(inspect,manifest),1):
  if value:bad.append(value)
  if i%50000==0:print('CHECKED_HASHES',i,len(manifest),flush=True)
if bad:errors.append(f'{len(bad)} image SHA256 mismatches')
groups=collections.defaultdict(set);hashes=collections.defaultdict(set)
for r in manifest:groups[r['leakage_group']].add(r['split']);hashes[r['content_sha256']].add(r['split'])
queue=read(ROOT/'AIC21_NOTSURE_QUEUE.csv')
if {r['path'] for r in queue}!={r['path'] for r in manifest if '(notsure)' in r['path']}:errors.append('Uncertain queue mismatch')
before_coco={r['path']:r['size'] for r in before if '/coco/' in r['path']};after_coco={p:s for p,s in actual.items() if '/coco/' in p}
if before_coco!=after_coco:errors.append('COCO inventory changed')
summary={'image_count_before':len(before),'image_count_after':len(actual),'bytes_before':sum(r['size'] for r in before),'bytes_after':sum(actual.values()),'manifest_rows':len(manifest),'all_image_sha256_checked':len(manifest),'image_hash_mismatches':bad,'image_files_deleted':0 if expected==actual else None,'split_or_source_changes':sum(Path(r['old_path']).parts[:2]!=Path(r['new_path']).parts[:2] for r in moves),'coco_unchanged':before_coco==after_coco,'cross_split_leakage_groups':sum(len(v)>1 for v in groups.values()),'cross_split_exact_hashes':sum(len(v)>1 for v in hashes.values()),'uncertainty_count':sum(r.get('review_category')=='class_uncertain' for r in manifest),'non_vehicle_or_fragment_count':sum(r.get('review_category')=='non_vehicle_or_fragment' for r in manifest),'errors':errors}
(REC/'INTEGRITY_CHECK.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if errors:raise SystemExit(1)
