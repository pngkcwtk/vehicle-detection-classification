import csv, os, collections, shutil, sys
ROOT='vehicle_classification_dataset_grouped_v5'
mp=os.path.join(ROOT,'manifest.csv'); ap=os.path.join(ROOT,'AUTO_LABEL_REVIEW.csv'); lp=os.path.join(ROOT,'LABEL_CORRECTIONS_TRUCK_TO_CAR.csv')
with open(mp,encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
with open(ap,encoding='utf-8-sig',newline='') as f: audit=list(csv.DictReader(f))
with open(lp,encoding='utf-8-sig',newline='') as f: ledger=list(csv.DictReader(f))
restore={r['new_path'] for r in ledger if r['source']=='coco'}
plan=[];target_seen=set(); class_by_path={}
for row in rows:
    old_rel=row['path']; old_cls=row['class_name']; new_cls=row['original_class'] if old_rel in restore else old_cls
    if old_rel in restore:
        row['class_name']=new_cls
        row['label_correction']=''
    base=os.path.basename(old_rel)
    new_rel=f"{row['split']}/{row['source']}/{new_cls}/{base}"
    if new_rel.lower() in target_seen:
        stem,ext=os.path.splitext(base);new_rel=f"{row['split']}/{row['source']}/{new_cls}/{stem}__dup{ext}";i=1
        while new_rel.lower() in target_seen:
            new_rel=f"{row['split']}/{row['source']}/{new_cls}/{stem}__dup_{i}{ext}";i+=1
    target_seen.add(new_rel.lower());class_by_path[old_rel]=new_rel
    old=os.path.join(ROOT,old_rel.replace('/',os.sep));new=os.path.join(ROOT,new_rel.replace('/',os.sep))
    plan.append((old_rel,new_rel,old,new))
assert len(rows)==257237 and len(target_seen)==len(rows)
# Check source files and final directories before moving; retain a rollback list for any failure.
missing=[o for _,_,o,_ in plan if not os.path.isfile(o)]
if missing: raise RuntimeError(f'{len(missing)} missing source files, e.g. {missing[:3]}')
if any(os.path.exists(n) for _,_,_,n in plan): raise RuntimeError('At least one destination already exists; refusing to overwrite')
# Move all files; roll back file moves if any filesystem or metadata write fails.
moved=[]
try:
    total=len(plan)
    for i,(old_rel,new_rel,old,new) in enumerate(plan,1):
        os.makedirs(os.path.dirname(new),exist_ok=True)
        os.replace(old,new);moved.append((old,new))
        if i%25000==0: print(f'MOVED {i}/{total}',flush=True)
    tmp=mp+'.tmp'
    with open(tmp,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(dict(r,path=class_by_path[r['path']]) for r in rows)
    os.replace(tmp,mp)
    # Update current path references while preserving historical audit paths.
    for a in audit:
        prior=a.get('current_path') or a['path']
        if prior in class_by_path:a['current_path']=class_by_path[prior]
        if prior in restore:a['status']='source_label_preserved_coco'
    audit_fields=list(audit[0].keys())
    with open(ap,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=audit_fields);w.writeheader();w.writerows(audit)
    open_rows=[]
    for a in audit:
        if a['status']!='relabelled_truck_to_car':
            q=dict(a);q['path']=q['current_path'];open_rows.append(q)
    with open(os.path.join(ROOT,'AUTO_LABEL_REVIEW_OPEN.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=audit_fields);w.writeheader();w.writerows(open_rows)
    # Correction ledger retains the earlier path pair and adds an unambiguous current path/status.
    for x in ledger:
        prior=x.get('current_path') or x['new_path']
        x['current_path']=class_by_path.get(prior,prior)
        x['status']='restored_original_coco_label' if x['source']=='coco' else 'aic21_correction_retained'
    ledger_fields=list(ledger[0].keys())+(['current_path','status'] if 'current_path' not in ledger[0] else [])
    with open(lp,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=ledger_fields);w.writeheader();w.writerows(ledger)
except Exception:
    for old,new in reversed(moved):
        if os.path.exists(new):os.makedirs(os.path.dirname(old),exist_ok=True);os.replace(new,old)
    raise
# Create all standard class directories under each source/split, including empty classes.
classes=['bicycle','car','motorcycle','bus','truck']
for split in ['train','val','test']:
    for source in ['coco','aic21']:
        for cls in classes: os.makedirs(os.path.join(ROOT,split,source,cls),exist_ok=True)
counts=collections.Counter((r['split'],r['source'],r['class_name']) for r in rows)
summary=['Vehicle Classification Dataset (source-separated)','Folder layout: split/source/class/image','Source folders: coco and aic21. COCO labels are preserved from the original COCO-derived dataset; 210 prior automated truck->car edits on COCO rows were reverted.','AIC21 has 1,040 conservative truck->car corrections retained plus 33 previously visually reviewed minivan corrections; see manifest and correction ledger.','AIC21 camera families remain grouped across splits. Vehicle identity across different cameras is unavailable, so cross-camera identity leakage cannot be ruled out.','Exact content duplicates across splits: 0','Leakage group violations: 0','', 'Counts by split/source/class:']
for split in ['train','val','test']:
    for source in ['coco','aic21']:
        for cls in classes:
            summary.append(f'{split:5} {source:5} {cls:12} {counts[(split,source,cls)]:7}')
open(os.path.join(ROOT,'summary.txt'),'w',encoding='utf-8').write('\n'.join(summary)+'\n')
open(os.path.join(ROOT,'SOURCES_LAYOUT.md'),'w',encoding='utf-8').write('''# โครงสร้าง dataset แยกตาม source\n\nโฟลเดอร์ภาพจัดเป็น `split/source/class/image` เพื่อดูหรือเลือกใช้แต่ละ source แยกกันได้\n\n```text\ntrain/\n  coco/{bicycle,car,motorcycle,bus,truck}/\n  aic21/{bicycle,car,motorcycle,bus,truck}/\nval/\n  coco/...\n  aic21/...\ntest/\n  aic21/...\n```\n\n`aic21` คือชุดที่ผู้ใช้เรียก ALC. `test/coco` ไม่มีภาพในชุดนี้. Label ของ COCO คงตาม source เดิม; label AIC21 มีการแก้เฉพาะรายการที่ระบุใน `manifest.csv` และ `LABEL_CORRECTIONS_TRUCK_TO_CAR.csv`. ใช้ manifest เป็นแหล่งอ้างอิง path, split, source และ class ปัจจุบัน.\n''')
with open(os.path.join(ROOT,'AUTO_AUDIT_REPORT_TH.md'),'a',encoding='utf-8') as f:
    f.write('''\n## แยกโฟลเดอร์ตาม source และคง label COCO\n\nจัดไฟล์ทั้งหมดเป็น `split/source/class/image`. คืน COCO 210 ภาพที่เคยถูกคัดกรองย้ายจาก truck เป็น car กลับตาม label เดิมของ COCO; คงการแก้ AIC21 1,040 ภาพไว้. รายการและ path ปัจจุบันดูได้จาก manifest/ledger.\n''')
print('DONE files',len(plan),'restored COCO labels',len(restore),'open review rows',len(open_rows),'counts',dict(counts),flush=True)
