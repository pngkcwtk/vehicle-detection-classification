"""Apply review decisions without overwriting images or changing dataset splits."""
import csv,json,os,hashlib,shutil,collections,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5'
REC=ROOT/'review_records'
CLASSES={'car','truck','bus','motorcycle','bicycle'}

def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows,fields=None):
 if fields is None:fields=list(dict.fromkeys(k for r in rows for k in r))
 tmp=p.with_suffix(p.suffix+'.tmp')
 with open(tmp,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def sha(p):
 with open(p,'rb') as f:return hashlib.sha256(f.read()).hexdigest()
def scope(p):
 parts=Path(p).parts
 return (parts[0],parts[1],parts[-1])
def observed_class(path,fallback):
 parts=Path(path).parts
 return parts[2] if len(parts)>3 and parts[2] in CLASSES else fallback

def apply():
 decisions=read(REC/'final_decisions.csv')
 rows=read(ROOT/'manifest.csv');fields=list(rows[0])
 if 'review_category' not in fields:fields.append('review_category')
 backup=REC/('before_apply_'+time.strftime('%Y%m%d_%H%M%S'))
 backup.mkdir(parents=True,exist_ok=False)
 for name in ['manifest.csv','AIC21_NOTSURE_QUEUE.csv','AUTO_LABEL_REVIEW.csv','AUTO_LABEL_REVIEW_OPEN.csv']:
  if (ROOT/name).exists():shutil.copy2(ROOT/name,backup/name)
 actual=set();byname=collections.defaultdict(list)
 for split in ['train','val','test']:
  for dp,ds,fs in os.walk(ROOT/split):
   for fn in fs:
    if Path(fn).suffix.lower() not in ['.jpg','.jpeg','.png']:continue
    rel=(Path(dp)/fn).relative_to(ROOT).as_posix();actual.add(rel);byname[scope(rel)].append(rel)
 exact={r['path'] for r in rows if r['path'] in actual}
 used=set(exact);active=[];missing=[];reconciled=[]
 for r in rows:
  old=r['path']
  if old not in actual:
   candidates=[p for p in byname.get(scope(old),[]) if p not in used]
   matches=[p for p in candidates if sha(ROOT/p)==r['content_sha256']]
   if len(matches)==1:
    new=matches[0];used.add(new);r['path']=new
    r['class_name']=observed_class(new,r['class_name'])
    r['label_status']='observed_existing_folder_assignment'
    r['review_basis']='Existing folder change observed before this review; matched image SHA256'
    r['review_category']='existing_folder_assignment'
    reconciled.append({'old_path':old,'new_path':new,'content_sha256':r['content_sha256']})
   else:
    missing.append(r);continue
  active.append(r)
 untracked=actual-{r['path'] for r in active}
 if untracked:
  save(REC/'UNTRACKED_EXISTING_FILES.csv',[{'path':p} for p in sorted(untracked)],['path'])
  raise RuntimeError(f'{len(untracked)} image files lack manifest records; resolve before moving')
 lookup={r['path']:r for r in active};moves=[];skips=[]
 logpath=REC/'APPLIED_MOVES.csv'
 cols=['old_path','new_path','previous_label','new_label','review_method','review_basis','content_sha256']
 with open(logpath,'w',encoding='utf-8-sig',newline='') as lf:
  lw=csv.DictWriter(lf,fieldnames=cols);lw.writeheader()
  for i,d in enumerate(decisions):
   old=d['path'];r=lookup.get(old)
   if not r or '(notsure)' not in old or not (ROOT/old).is_file():
    skips.append({'path':old,'reason':'File changed externally or absent; no move made'});continue
   label=d['new_class'];method=d['review_method']
   if d['action']=='keep_uncertain' and Path(old).parts[2]!='no detection (notsure)':
    r['label_status']='needs_visual_review';r['review_category']='class_uncertain'
    r['review_basis']=d['review_basis'];continue
   if sha(ROOT/old)!=r['content_sha256']:
    skips.append({'path':old,'reason':'Image content differs from manifest SHA256'});continue
   previous=r['class_name'];filename=Path(old).name
   previous_status={k:r.get(k,'') for k in ['label_status','review_category','review_basis']}
   if d['action']=='non_vehicle':
    parent=f"{r['split']}/aic21/no detection (notsure)/{previous}"
    label=previous;r['label_status']='non_vehicle_or_fragment_review';r['review_category']='non_vehicle_or_fragment'
   elif d['action']=='keep_uncertain':
    parent=f"{r['split']}/aic21/{previous} (notsure)"
    label=previous;r['label_status']='needs_visual_review';r['review_category']='class_uncertain'
   else:
    if label not in CLASSES:raise ValueError(label)
    parent=f"{r['split']}/aic21/{label}"
    r['label_status']=method;r['review_category']='reviewed_vehicle_class'
   new=f'{parent}/{filename}'
   if new!=old:
    target=ROOT/new;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
     stem=Path(filename).stem;suffix=Path(filename).suffix;counter=0
     while target.exists():
      counter+=1;new=f"{parent}/{stem}__review_{r['content_sha256'][:8]}_{counter}{suffix}";target=ROOT/new
    assert Path(new).parts[0]==r['split'] and Path(new).parts[1]=='aic21'
    try:os.rename(ROOT/old,target)
    except OSError as e:
     r.update(previous_status)
     skips.append({'path':old,'reason':'Move failed: '+str(e)});continue
    del lookup[old];lookup[new]=r;r['path']=new
   r['class_name']=label;r['review_basis']=d['review_basis']
   if label!=previous:
    r['label_correction']=(r.get('label_correction','')+'; ' if r.get('label_correction') else '')+f'{previous} -> {label}; pickup=truck; minivan=car; {method}'
   entry={'old_path':old,'new_path':new,'previous_label':previous,'new_label':label,'review_method':method,'review_basis':d['review_basis'],'content_sha256':r['content_sha256']}
   moves.append(entry);lw.writerow(entry);lf.flush()
   if len(moves)%2000==0:print('APPLIED',len(moves),flush=True)
 save(ROOT/'manifest.csv',active,fields)
 save(REC/'MISSING_EXISTING_FILES.csv',missing,fields)
 save(REC/'EXISTING_FOLDER_CHANGES.csv',reconciled,['old_path','new_path','content_sha256'])
 save(REC/'SKIPPED_CHANGES.csv',skips,['path','reason'])
 path_updates={r['old_path']:r['new_path'] for r in reconciled}
 path_updates.update({r['old_path']:r['new_path'] for r in moves})
 final_by_path={r['path']:r for r in active}
 for name in ['AUTO_LABEL_REVIEW.csv','AUTO_LABEL_REVIEW_OPEN.csv']:
  p=ROOT/name
  if not p.exists():continue
  ledger=read(p)
  for x in ledger:
   old=x.get('current_path') or x['path'];new=path_updates.get(old,old)
   x['current_path']=new
   if new in final_by_path:
    x['status']=final_by_path[new]['label_status'];x['current_class_name']=final_by_path[new]['class_name']
  if name.endswith('_OPEN.csv'):
   closed={'assistant_visual_review','auto_reviewed_with_visual_references','auto_reviewed_same_camera_visual_references','auto_reviewed_same_camera_geometric_match','visually_reviewed_car_minivan','observed_existing_folder_assignment'}
   ledger=[x for x in ledger if x['current_path'] in final_by_path and ('(notsure)' in x['current_path'] or x['status'] not in closed)]
  old_fields=list(read(backup/name)[0]) if (backup/name).exists() else list(ledger[0])
  if 'current_class_name' not in old_fields:old_fields.append('current_class_name')
  save(p,ledger,old_fields)
 queue=[r for r in active if '(notsure)' in r['path']]
 save(ROOT/'AIC21_NOTSURE_QUEUE.csv',queue,fields)
 # Remove only empty uncertainty directories, bottom-up.
 for split in ['train','val','test']:
  for dp,ds,fs in os.walk(ROOT/split/'aic21',topdown=False):
   if '(notsure)' in dp and not os.listdir(dp):os.rmdir(dp)
 counts=collections.Counter((r['split'],r['class_name']) for r in active if r['source']=='aic21')
 summary={'active_manifest_rows':len(active),'missing_existing_rows_archived':len(missing),
          'existing_folder_changes_reconciled':len(reconciled),'decisions_applied':len(moves),
          'physical_moves':sum(r['old_path']!=r['new_path'] for r in moves),'remaining_uncertain':len(queue),
          'skipped_external_changes':len(skips),'counts':{str(k):v for k,v in counts.items()}}
 with open(REC/'APPLY_SUMMARY.json','w',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
 print(json.dumps(summary),flush=True)

if __name__=='__main__':apply()
