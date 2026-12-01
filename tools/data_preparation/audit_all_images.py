import csv, os, time, collections
from ultralytics import YOLO
root='vehicle_classification_dataset_grouped_v5'
manifest=os.path.join(root,'manifest.csv')
out=os.path.join(root,'AUTO_LABEL_REVIEW.csv')
summary_path=os.path.join(root,'AUTO_AUDIT_SUMMARY.txt')
mapc={1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck'}
with open(manifest,encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
model=YOLO('yolov8n.pt')
counts=collections.Counter(); class_counts=collections.Counter(); flagged=0; start=time.time(); batch_size=256
with open(out,'w',encoding='utf-8-sig',newline='') as wf:
 w=csv.writer(wf); w.writerow(['path','source','split','manifest_label','yolo_top_vehicle_class','top_confidence','candidate_counts','review_reason'])
 for i in range(0,len(rows),batch_size):
  batch=rows[i:i+batch_size]; paths=[os.path.join(root,r['path'].replace('/',os.sep)) for r in batch]
  results=model.predict(paths,imgsz=160,conf=0.08,verbose=False,device='cpu',batch=batch_size)
  for row,result in zip(batch,results):
   found=[]
   for cls,conf in zip(result.boxes.cls.tolist(),result.boxes.conf.tolist()):
    ci=int(cls)
    if ci in mapc: found.append((mapc[ci],float(conf)))
   n=collections.Counter(x[0] for x in found); class_counts.update(n.keys())
   pred=max(found,key=lambda x:x[1]) if found else ('none',0.0)
   counts[(row['class_name'],pred[0])]+=1
   reasons=[]
   if pred[0]=='none': reasons.append('no_vehicle_detected_by_yolov8n')
   elif pred[0]!=row['class_name']: reasons.append('detector_class_disagrees_with_manifest')
   if pred[1]<0.20 and pred[0]!='none': reasons.append('low_confidence_under_0.20')
   if reasons:
    flagged+=1; w.writerow([row['path'],row['source'],row['split'],row['class_name'],pred[0],f'{pred[1]:.4f}',';'.join(f'{k}:{v}' for k,v in n.items()),';'.join(reasons)])
  if (i//batch_size)%100==0:
   wf.flush(); elapsed=time.time()-start; done=min(i+len(batch),len(rows)); rate=done/max(elapsed,0.001)
   print(f'PROGRESS {done}/{len(rows)} {done/len(rows)*100:.1f}% flagged={flagged} rate={rate:.1f}/s ETA_min={(len(rows)-done)/rate/60:.1f}',flush=True)
with open(summary_path,'w',encoding='utf-8') as f:
 f.write('AUTOMATED IMAGE TRIAGE — NOT A HUMAN FULL VISUAL AUDIT\n')
 f.write(f'Images processed: {len(rows)}\nFlagged for review (no detection, class disagreement, or low confidence): {flagged}\n')
 f.write('Detector: local Ultralytics YOLOv8n COCO pretrained, CPU, 160px inference, confidence threshold 0.08. It is a triage signal only; tiny vehicle crops, occlusion, class policy (especially pickups), and domain shift cause false positives/negatives. Do not treat predictions as corrected labels.\n\nCounts by manifest class and detector top class:\n')
 for (lab,pred),n in sorted(counts.items()): f.write(f'{lab} -> {pred}: {n}\n')
print(f'DONE processed={len(rows)} flagged={flagged} elapsed_min={(time.time()-start)/60:.1f}',flush=True)
