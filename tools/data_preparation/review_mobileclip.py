import os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'tools'/'review_runtime'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
import json,csv,time,collections,argparse
from concurrent.futures import ThreadPoolExecutor
import torch,numpy as np,open_clip
from PIL import Image,ImageOps
from timm.utils import reparameterize_model

ROOT=BASE/'vehicle_classification_dataset_grouped_v5';REC=ROOT/'review_records'
LEAVES={
 'sedan':('car','a passenger car, a sedan or hatchback'),
 'suv':('car','a sport utility vehicle, an SUV with a fully enclosed rear passenger compartment'),
 'minivan':('car','a minivan, a family passenger van'),
 'passenger_van':('car','a passenger van with windows along the sides'),
 'pickup':('truck','a pickup truck with an open cargo bed behind its cab'),
 'pickup_canopy':('truck','a pickup truck with a camper shell or canopy covering its cargo bed'),
 'box_truck':('truck','a box truck, a commercial delivery truck'),
 'semi_truck':('truck','a semi truck, a tractor trailer, a heavy freight truck'),
 'bus':('bus','a bus or minibus for public passenger transportation'),
 'motorcycle':('motorcycle','a motorcycle or motor scooter'),
 'bicycle':('bicycle','a bicycle'),
 'cargo_van':('uncertain','a commercial cargo van with solid panels instead of passenger windows'),
 'sign':('non_vehicle_or_fragment','a traffic sign or road sign'),
 'fragment':('non_vehicle_or_fragment','a tightly cropped vehicle part, a license plate or wheel, not a whole vehicle'),
 'empty':('non_vehicle_or_fragment','an empty road or background with no vehicle'),
}

def scan(pilot=False,threads=3):
 torch.set_num_threads(threads)
 model,_,preprocess=open_clip.create_model_and_transforms('MobileCLIP2-S0',pretrained=str(BASE/'tools/review_models/mobileclip2_s0.pt'),image_mean=(0.,0.,0.),image_std=(1.,1.,1.),image_interpolation='bilinear')
 model.eval();model=reparameterize_model(model).to(memory_format=torch.channels_last)
 tokenizer=open_clip.get_tokenizer('MobileCLIP2-S0')
 texts=[];templates=['A photo of {}.','A cropped traffic camera image of {}.','A low resolution photo of {}.']
 with torch.inference_mode():
  for _,desc in LEAVES.values():
   z=model.encode_text(tokenizer([t.format(desc) for t in templates]));z=torch.nn.functional.normalize(z,dim=-1).mean(0)
   texts.append(torch.nn.functional.normalize(z,dim=-1))
 text=torch.stack(texts)
 indexfile=REC/('seed_paths.json' if pilot else 'feature_index.json')
 with open(indexfile,encoding='utf-8') as f:paths=json.load(f)
 out=REC/('mobileclip_pilot.csv' if pilot else 'mobileclip_predictions.csv')
 feat=np.lib.format.open_memmap(REC/('mobileclip_pilot_features.npy' if pilot else 'mobileclip_features.npy'),mode='w+',dtype=np.float16,shape=(len(paths),512))
 def load(p):
  try:
   with Image.open(ROOT/p) as im:
    im=ImageOps.exif_transpose(im).convert('RGB');im=ImageOps.pad(im,(256,256),method=Image.Resampling.BICUBIC,color=(127,127,127))
    return preprocess(im),''
  except Exception as e:return None,str(e)
 groups=list(dict.fromkeys(g for g,desc in LEAVES.values()));leafnames=list(LEAVES)
 fields=['path','feature_index','error','proposed_class','class_probability','class_margin','top_subtype','subtype_probability','top_similarity']+[g+'_probability' for g in groups]
 start=time.time()
 with ThreadPoolExecutor(max_workers=4) as pool,open(out,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for begin in range(0,len(paths),64):
   control=REC/'mobileclip_threads.txt'
   if control.exists():
    requested=int(control.read_text().strip())
    if requested!=torch.get_num_threads():torch.set_num_threads(requested)
   chunk=paths[begin:begin+64];images=list(pool.map(load,chunk));good=[i for i,(x,e) in enumerate(images) if x is not None]
   if good:
    x=torch.stack([images[i][0] for i in good]).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
     z=model.encode_image(x,normalize=True);sim=z@text.T;p=(100*sim).softmax(-1)
    feat[[begin+i for i in good]]=z.numpy().astype(np.float16)
    gp=torch.stack([p[:,[j for j,(gg,d) in enumerate(LEAVES.values()) if gg==g]].sum(-1) for g in groups],dim=-1)
    vals,inds=gp.sort(descending=True)
    for k,i in enumerate(good):
     top=int(p[k].argmax());row={'path':chunk[i],'feature_index':begin+i,'error':'','proposed_class':groups[int(inds[k,0])],
       'class_probability':float(vals[k,0]),'class_margin':float(vals[k,0]-vals[k,1]),'top_subtype':leafnames[top],
       'subtype_probability':float(p[k,top]),'top_similarity':float(sim[k,top])}
     row.update({g+'_probability':float(gp[k,j]) for j,g in enumerate(groups)});w.writerow(row)
   for i,(x,e) in enumerate(images):
    if x is None:w.writerow({'path':chunk[i],'feature_index':begin+i,'error':e})
   f.flush();feat.flush();done=min(begin+len(chunk),len(paths));elapsed=time.time()-start
   if begin==0 or done%2048==0 or done==len(paths):print(f'MOBILECLIP {done}/{len(paths)} rate={done/max(elapsed,.01):.1f}/s ETA_min={(len(paths)-done)/max(done/max(elapsed,.01),.01)/60:.1f}',flush=True)
 print('DONE',out,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--threads',type=int,default=3);a=ap.parse_args();scan(a.pilot,a.threads)
