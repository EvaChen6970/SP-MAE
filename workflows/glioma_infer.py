#!/usr/bin/env python3
from __future__ import annotations
import os, argparse,csv,hashlib,io,json,sys
from pathlib import Path
import numpy as np
import torch
REPO=str(Path(__file__).resolve().parents[1] / 'src'); CODE=os.environ.get('VIPMAE_EXTERNAL_REPO', REPO)
for p in (REPO,CODE):
 if p not in sys.path:sys.path.insert(0,p)
from vipmae_final.data import glioma as task
from vipmae_final.training import runner_base as runner
from vipmae_final.features.foundation_models import load_virtues,load_uni2h,extract_uni2h
from vipmae_final.models.histology_proteomics import HistologyProteomicsModel
class Args:
 vipmae_repo=CODE; virtues_root=os.environ.get('VIRTUES_ROOT'); virtues_config=os.environ.get('VIRTUES_CONFIG'); virtues_weights=os.environ.get('VIRTUES_WEIGHTS'); marker_map=os.environ.get('VIRTUES_MARKER_MAP'); marker_embeddings=os.environ.get('VIRTUES_MARKER_EMBEDDINGS'); virtues_cache=os.environ.get('VIPMAE_VIRTUES_CACHE','.cache/vipmae/virtues'); uni2h_checkpoint=os.environ.get('UNI2H_CHECKPOINT'); lora_rank=0; lora_alpha=16.; lora_dropout=.05
def pcc(a,b):
 a=np.asarray(a,float).ravel();b=np.asarray(b,float).ravel();a-=a.mean();b-=b.mean();d=np.sqrt(np.dot(a,a)*np.dot(b,b));return float(np.dot(a,b)/d) if np.isfinite(d) and d>1e-12 else 0.
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--cache',default=os.environ.get('VIPMAE_PATCH_CACHE','cache/glioma'));ap.add_argument('--checkpoint',default=None);ap.add_argument('--out',required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--mode',choices=['he-only','he4','he8','he12'],default='he4');ap.add_argument('--max-patches',type=int,default=None);ap.add_argument('--ablations',nargs='+',choices=['full','no_gate','no_query_attention','no_query_modulation'],default=['full','no_gate','no_query_attention','no_query_modulation']);a=ap.parse_args()
 run=Path(a.run);cache=Path(a.cache);split=json.loads((run/'split.json').read_text());ckpt=Path(a.checkpoint) if a.checkpoint else run/'best.pt';blob=ckpt.read_bytes();digest=hashlib.sha256(blob).hexdigest();state=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
 task.MANIFEST=Path(os.environ.get('VIPMAE_GLIOMA_MANIFEST','data/glioma/manifest.json'));manifest=task.load_manifest();task.ALL_ITEMS=task.make_items(manifest);task.SOURCE_MAPS=task.sample_maps(task.ALL_ITEMS);task.load_patch_cache(task.ALL_ITEMS);task.STATS=json.loads((run/'train_stats.json').read_text());runner.PANEL=task.PANEL
 if state.get('config',{}).get('panel')!=task.PANEL:raise RuntimeError('checkpoint panel mismatch')
 pairs=runner.resolve_virtues_markers(Args);vi=[i for i,_ in pairs];n={'he-only':0,'he4':4,'he8':8,'he12':12}[a.mode];visible_indices=vi[:n];visible_names=[task.PANEL[i] for i in visible_indices];hidden_names=[m for i,m in enumerate(task.PANEL) if i not in visible_indices]
 test_samples=set(split['test_samples']);rows=[x for x in task.ALL_ITEMS if x['sample'] in test_samples]
 if len(rows)!=int(split['test_patches']):raise RuntimeError(f'test patch mismatch {len(rows)} != {split["test_patches"]}')
 train_keys={(x['sample'],int(x['x']),int(x['y'])) for x in task.ALL_ITEMS if x['sample'] in set(split['train_samples'])};test_keys={(x['sample'],int(x['x']),int(x['y'])) for x in rows}
 if train_keys & test_keys:raise RuntimeError('train/test patch overlap')
 device=torch.device(a.device if torch.cuda.is_available() else 'cpu');virtues,chids=load_virtues(Args,device,[n for _,n in pairs]);he_model,_=load_uni2h(Args,device);model=HistologyProteomicsModel(len(task.PANEL),256,6,8,he_feature_dim=1536,sp_feature_dim=512).to(device);model.load_state_dict(state['model'],strict=True);model.eval();he_model.eval()
 ds=task.GliomaDataset(rows,{}, {},task.STATS,vi,False,int(split['seed']));ds.eval_task={'he4':'fixed4','he8':'fixed8','he12':'fixed12'}.get(a.mode,'fixed4');total=len(ds) if a.max_patches is None else min(len(ds),a.max_patches);allv={z:{m:[] for m in task.PANEL} for z in a.ablations};hiddenv={z:{m:[] for m in hidden_names} for z in a.ablations};pa={z:[] for z in a.ablations};ph={z:[] for z in a.ablations};records=[]
 print(json.dumps({'event':'test_start','epoch':state['epoch'],'mode':a.mode,'device':str(device),'test_patches':len(rows),'evaluating':total,'test_samples':sorted(test_samples),'visible_inputs':visible_names,'panel_count':len(task.PANEL),'dapi_included':True}),flush=True)
 with torch.inference_mode():
  for pos in range(total):
   b0=ds[pos];b={k:(v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k,v in b0.items()};he=b['he'].to(device);visible=b['visible'].to(device);hf=extract_uni2h(he_model,he[:,:3],device,False)
   if a.mode=='he-only':he[:,3]=0;visible=torch.zeros_like(visible);sf=torch.zeros((1,28,28,512),dtype=he.dtype,device=device)
   else:sf=runner.online_sp_features_batch(virtues,chids,b['codex'].to(device),b['visible_virtues'].to(device),b['q999_virtues'].to(device),device)
   target=b['target'].numpy()[0];record={'sample':b['sample'][0],'x':int(b['x'][0]),'y':int(b['y'][0])}
   for z in a.ablations:
    pred=model(he,channel_mask=~visible.bool(),he_features=hf,sp_features=sf,return_logits=True,ablation=z).float().cpu().numpy()[0];scores=[pcc(target[i],pred[i]) for i in range(len(task.PANEL))];pa[z].append(float(np.mean(scores)));ph[z].append(float(np.mean([scores[i] for i,m in enumerate(task.PANEL) if m in hidden_names])))
    for i,m in enumerate(task.PANEL):allv[z][m].append(scores[i]); hiddenv[z][m].append(scores[i]) if m in hiddenv[z] else None;record[f'pcc_{z}_{m}']=scores[i]
    record[f'patch_macro_pcc_{z}_hidden']=ph[z][-1]
   records.append(record)
   if (pos+1)%100==0 or pos+1==total:print(json.dumps({'progress':pos+1,'total':total}),flush=True)
 if hashlib.sha256(ckpt.read_bytes()).hexdigest()!=digest:raise RuntimeError('checkpoint changed during testing')
 variants={}
 for z in a.ablations:
  ma={m:float(np.mean(v)) for m,v in allv[z].items()};mh={m:float(np.mean(v)) for m,v in hiddenv[z].items()};variants[z]={'overall_pcc_all':float(np.mean(list(ma.values()))),'overall_pcc_hidden':float(np.mean(list(mh.values()))),'patch_macro_pcc_all':float(np.mean(pa[z])),'patch_macro_pcc_hidden':float(np.mean(ph[z])),'pcc_by_marker':ma,'pcc_by_hidden_marker':mh}
 result={'checkpoint':str(ckpt),'checkpoint_sha256':digest,'epoch':state['epoch'],'mode':a.mode,'ablations':a.ablations,'test_patches':len(rows),'evaluated_patches':total,'test_samples':sorted(test_samples),'panel_count':len(task.PANEL),'dapi_included':True,'visible_input_markers':visible_names,'hidden_markers':hidden_names,'pcc_definition':'Pixel Pearson per patch; marker means across test patches; macro PCC is unweighted mean of marker means.','variants':variants};out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));
 with out.with_suffix('.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()


