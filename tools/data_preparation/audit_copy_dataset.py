import os,csv,json,hashlib,io,time,collections,re,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5'
OUT=ROOT/'classification_copy_review';OUT.mkdir(exist_ok=True)
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows,fields):
 with open(p,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
manifest={r['path']:r for r in read(ROOT/'manifest.csv')};ledger={r['current_path']:r for r in read(ROOT/'AUTO_LABEL_REVIEW.csv') if r['current_path']}
items=[]
for split in ['train','val','test']:
 base=ROOT/(split+' - Copy')
 for dp,ds,fs in os.walk(base):
  for fn in fs:
   p=Path(dp)/fn
   if p.suffix.lower() not in ['.jpg','.jpeg','.png','.bmp','.webp']:continue
   rel=p.relative_to(base).as_posix();parts=Path(rel).parts;canonical=split+'/'+rel
   items.append({'path':p.relative_to(ROOT).as_posix(),'canonical_path':canonical,'split':split,'source':parts[0],'class_name':parts[1] if len(parts)>2 else '', 'bytes':p.stat().st_size})
def inspect(r):
 r=dict(r);r.update(width=0,height=0,sha256='',decode_error='',manifest_match='',prior_detector='',prior_confidence='',prior_review_reason='',prior_status='')
 try:
  b=(ROOT/r['path']).read_bytes();r['sha256']=hashlib.sha256(b).hexdigest()
  with Image.open(io.BytesIO(b)) as im:im.load();r['width'],r['height']=im.size
 except Exception as e:r['decode_error']=str(e)
 m=manifest.get(r['canonical_path']);r['manifest_match']='missing_record' if not m else ('match' if m['content_sha256']==r['sha256'] and m['class_name']==r['class_name'] else 'mismatch')
 l=ledger.get(r['canonical_path'])
 if l:r.update(prior_detector=l['yolo_top_vehicle_class'],prior_confidence=l['top_confidence'],prior_review_reason=l['review_reason'],prior_status=l['status'])
 return r
rows=[];start=time.time()
with ThreadPoolExecutor(max_workers=16) as pool:
 for i,r in enumerate(pool.map(inspect,items),1):
  rows.append(r)
  if i%10000==0:print('COPY_AUDIT',i,len(items),'elapsed_seconds',round(time.time()-start),flush=True)
save(OUT/'IMAGE_AUDIT.csv',rows,list(rows[0]))
hashes=collections.defaultdict(list);groups=collections.defaultdict(set)
for r in rows:
 hashes[r['sha256']].append(r)
 m=manifest.get(r['canonical_path'])
 if r['source']=='aic21' and m:group=m['leakage_group']
 else:
  match=re.match(r'((?:train|val)2017_\d+)_',Path(r['path']).stem);group='coco:'+match.group(1) if match else 'unidentified:'+r['path']
 groups[group].add(r['split'])
duplicates=[{'sha256':h,'paths':' | '.join(x['path'] for x in rs),'split_count':len({x['split'] for x in rs}),'class_count':len({x['class_name'] for x in rs})} for h,rs in hashes.items() if h and len(rs)>1]
save(OUT/'EXACT_DUPLICATES.csv',duplicates,['sha256','paths','split_count','class_count'])
summary={'images':len(rows),'by_split':dict(collections.Counter(r['split'] for r in rows)),'by_class':dict(collections.Counter(r['class_name'] for r in rows)), 'by_split_source_class':dict(collections.Counter('/'.join([r['split'],r['source'],r['class_name']]) for r in rows)), 'decode_errors':sum(bool(r['decode_error']) for r in rows),'manifest_mismatches':sum(r['manifest_match']!='match' for r in rows),'uncertain_folder_images':sum('(notsure)' in r['path'] for r in rows),'exact_duplicate_groups':len(duplicates),'exact_duplicate_groups_cross_split':sum(x['split_count']>1 for x in duplicates),'exact_duplicate_groups_conflicting_class':sum(x['class_count']>1 for x in duplicates),'source_groups_cross_split':sum(len(s)>1 for s in groups.values()),'short_side_under16':sum(min(r['width'],r['height'])<16 for r in rows),'short_side_under24':sum(min(r['width'],r['height'])<24 for r in rows),'short_side_under32':sum(min(r['width'],r['height'])<32 for r in rows)}
(OUT/'AUDIT_SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
# Explicitly separate reproducible random samples from targeted risk samples.
random.Random(1729).shuffle(rows);selected=[]
for key in sorted({(r['split'],r['source'],r['class_name']) for r in rows}):
 pool=[r for r in rows if (r['split'],r['source'],r['class_name'])==key];selected+=pool[:24]
seen={r['path'] for r in selected};risks=[r for r in rows if r['path'] not in seen and r['prior_detector'] and r['prior_detector'] not in [r['class_name'],'none'] and r['prior_status'] not in ['assistant_visual_review','auto_reviewed_with_visual_references','auto_reviewed_same_camera_visual_references','auto_reviewed_same_camera_geometric_match']]
risks.sort(key=lambda r:-float(r['prior_confidence'] or 0));selected+=[dict(r,sample_reason='targeted_detector_disagreement') for r in risks[:480]]
tiny=[r for r in rows if r['path'] not in {x['path'] for x in selected} and min(r['width'],r['height'])<24];selected+=[dict(r,sample_reason='tiny_crop') for r in tiny[:96]]
for r in selected:r.setdefault('sample_reason','stratified_random')
(OUT/'VISUAL_REVIEW_INDEX.json').write_text(json.dumps(selected,indent=2));print('VISUAL_SAMPLES',len(selected),'RISK_POOL',len(risks),flush=True)
for start in range(0,len(selected),48):
 sheet=Image.new('RGB',(1200,1200),'white');d=ImageDraw.Draw(sheet)
 for k,r in enumerate(selected[start:start+48]):
  try:
   with Image.open(ROOT/r['path']) as im:im=ImageOps.contain(im.convert('RGB'),(194,110))
   x=k%6*200;y=k//6*150;sheet.paste(im,(x+(194-im.width)//2,y));d.text((x+2,y+111),f"{start+k:04d} {r['class_name']} {r['source']} {r['split']}",fill='black');d.text((x+2,y+127),f"{r['width']}x{r['height']} det={r['prior_detector']}",fill='black')
  except Exception:pass
 sheet.save(OUT/f'visual_{start//48:03d}.jpg',quality=95)
