"""Image-based AIC21 triage. Predictions are evidence, not human verification."""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import csv, json, time, collections, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
import timm
from PIL import Image, ImageOps, ImageDraw
from torchvision import transforms
from torchvision.models import ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1] / 'vehicle_classification_dataset_grouped_v5'
RECORDS = ROOT / 'review_records'
LABELS = ResNet18_Weights.DEFAULT.meta['categories']
GROUPS = {
    'car': [436,468,511,609,627,656,661,751,817],
    'truck': [555,569,675,717,864,867],
    'bus': [654,779,874],
    'motorcycle': [665,670],
    'bicycle': [444,671],
}

def read_csv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def scan(limit=0):
    RECORDS.mkdir(exist_ok=True)
    paths = sorted(Path(dp)/name for dp,ds,fs in os.walk(ROOT)
                   if '(notsure)' in dp and 'aic21' in Path(dp).parts
                   for name in fs if Path(name).suffix.lower() in ('.jpg','.jpeg','.png'))
    # Spread cameras and classes throughout each early batch, reproducibly.
    import random
    random.Random(20261017).shuffle(paths)
    if limit: paths = paths[:limit]
    out = RECORDS / ('predictions_pilot.csv' if limit else 'predictions.csv')
    torch.set_num_threads(6)
    models = [timm.create_model(n, pretrained=True).eval().to(memory_format=torch.channels_last)
              for n in ('convnext_pico.d1_in1k','regnety_004.tv2_in1k')]
    transform = transforms.Compose([
        transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
    ])
    def load(p):
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                # Letterbox preserves the full crop, including a pickup bed.
                im = ImageOps.pad(im,(224,224),method=Image.Resampling.BICUBIC,color=(127,127,127))
                return transform(im), ''
        except Exception as e:
            return None, str(e)
    feature_path=RECORDS / ('pilot_features.npy' if limit else 'features.npy')
    features=np.lib.format.open_memmap(feature_path,mode='w+',dtype=np.float16,
                                     shape=(len(paths),sum(m.num_features for m in models)))
    with open(RECORDS / ('pilot_index.json' if limit else 'feature_index.json'),'w',encoding='utf-8') as f:
        json.dump([p.relative_to(ROOT).as_posix() for p in paths],f)
    fields=['path','feature_index','error','ensemble_class','ensemble_score','margin','model1_class','model1_score',
            'model1_top_label','model1_top_probability','model2_class','model2_score','model2_top_label',
            'model2_top_probability','vehicle_probability','car_probability','truck_probability',
            'bus_probability','motorcycle_probability','bicycle_probability','model_agrees','top_labels_are_vehicles']
    start=time.time(); valid=0
    with ThreadPoolExecutor(max_workers=6) as pool, open(out,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for begin in range(0,len(paths),64):
            batch=paths[begin:begin+64]
            images=list(pool.map(load,batch))
            indices=[i for i,(x,e) in enumerate(images) if x is not None]
            if indices:
                x=torch.stack([images[i][0] for i in indices]).contiguous(memory_format=torch.channels_last)
                with torch.inference_mode():
                    vectors=[model.forward_head(model.forward_features(x),pre_logits=True) for model in models]
                    probs=[model.get_classifier()(z).softmax(-1).cpu() for model,z in zip(models,vectors)]
                    features[[begin+i for i in indices]]=torch.cat([
                        torch.nn.functional.normalize(z,dim=-1) for z in vectors],dim=-1).cpu().numpy().astype(np.float16)
                grouped=[torch.stack([p[:,ids].sum(-1) for ids in GROUPS.values()],dim=-1) for p in probs]
                ensemble=(grouped[0]+grouped[1])/2
                vehicle=ensemble.sum(-1)
                conditional=ensemble/vehicle[:,None].clamp_min(1e-9)
                for k,i in enumerate(indices):
                    values,idx=conditional[k].sort(descending=True)
                    groups=list(GROUPS)
                    rec={'path':batch[i].relative_to(ROOT).as_posix(),'feature_index':begin+i,'error':'',
                         'ensemble_class':groups[int(idx[0])],'ensemble_score':f'{float(values[0]):.6f}',
                         'margin':f'{float(values[0]-values[1]):.6f}',
                         'vehicle_probability':f'{float(vehicle[k]):.6f}'}
                    agrees=[]; top_vehicle=[]
                    for mi in range(2):
                        g=grouped[mi][k]; gi=int(g.argmax()); top=int(probs[mi][k].argmax())
                        rec.update({f'model{mi+1}_class':groups[gi],
                                    f'model{mi+1}_score':f'{float(g[gi]/g.sum().clamp_min(1e-9)):.6f}',
                                    f'model{mi+1}_top_label':LABELS[top],
                                    f'model{mi+1}_top_probability':f'{float(probs[mi][k][top]):.6f}'})
                        agrees.append(gi);top_vehicle.append(any(top in ids for ids in GROUPS.values()))
                    for j,group in enumerate(groups):rec[group+'_probability']=f'{float(conditional[k,j]):.6f}'
                    rec['model_agrees']=str(agrees[0]==agrees[1])
                    rec['top_labels_are_vehicles']=str(all(top_vehicle))
                    writer.writerow(rec);valid+=1
            for i,(x,e) in enumerate(images):
                if x is None:writer.writerow({'path':batch[i].relative_to(ROOT).as_posix(),'feature_index':begin+i,'error':e})
            f.flush()
            features.flush()
            done=min(begin+len(batch),len(paths)); elapsed=time.time()-start
            if begin==0 or done%2048==0 or done==len(paths):
                print(f'PROGRESS {done}/{len(paths)} rate={done/max(elapsed,.01):.1f}/s elapsed_min={elapsed/60:.1f} ETA_min={(len(paths)-done)/max(done/max(elapsed,.01),.01)/60:.1f}',flush=True)
    print(f'DONE valid={valid} total={len(paths)} output={out}',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args();scan(args.limit)
