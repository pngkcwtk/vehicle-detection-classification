import json
from refine_notsure_review import REC

def record():
 with open(REC/'visual_groups.json',encoding='utf-8') as f:groups=json.load(f)
 with open(REC/'group_labels.json',encoding='utf-8') as f:labels=json.load(f)
 mapping={'C':'car','T':'truck','B':'bus','M':'motorcycle','Y':'bicycle','U':'uncertain','X':'non_vehicle_or_fragment'}
 out=[]
 for key,text in labels.items():
  i=int(key);g=groups[i];assert len(text)==len(g['sample_paths']),(i,text,len(g['sample_paths']))
  for path,label in zip(g['sample_paths'],text):
   out.append({'path':path,'visual_label':mapping[label],
               'basis':f"Assistant inspected this numbered group representative crop; group={g['group_id']}; pickup=truck; minivan=car",
               'group_index':i,'group_id':g['group_id']})
 with open(REC/'group_annotations.json','w',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
 print('GROUP_ANNOTATIONS',len(out),'groups',len(labels),flush=True)

if __name__=='__main__':record()
