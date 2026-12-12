#!/usr/bin/env python3
"""Inference for the Bone Marrow cohort using a local patch cache."""
from __future__ import annotations
import os, argparse, csv, hashlib, io, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

CODE = os.environ.get("VIPMAE_EXTERNAL_REPO", str(Path(__file__).resolve().parents[1] / "src"))
FINAL_SRC = str(Path(__file__).resolve().parents[1] / "src")
if FINAL_SRC not in sys.path: sys.path.insert(0, FINAL_SRC)
if CODE not in sys.path: sys.path.insert(0, CODE)
from vipmae_final.training import runner_base as runner
from vipmae_final.features.foundation_models import load_virtues, load_uni2h, extract_uni2h
from vipmae_final.models.histology_proteomics import HistologyProteomicsModel

class EvalArgs:
    vipmae_repo = CODE
    virtues_root = os.environ.get("VIRTUES_ROOT")
    virtues_config = os.environ.get("VIRTUES_CONFIG")
    virtues_weights = os.environ.get("VIRTUES_WEIGHTS")
    marker_map = os.environ.get("VIRTUES_MARKER_MAP")
    marker_embeddings = os.environ.get("VIRTUES_MARKER_EMBEDDINGS")
    virtues_cache = os.environ.get("VIPMAE_VIRTUES_CACHE", ".cache/vipmae/virtues")
    uni2h_checkpoint = os.environ.get("UNI2H_CHECKPOINT")
    lora_rank = 0
    lora_alpha = 16.0
    lora_dropout = 0.05

def pcc(a, b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    a-=a.mean(); b-=b.mean(); d=np.sqrt(np.dot(a,a)*np.dot(b,b))
    return float(np.dot(a,b)/d) if np.isfinite(d) and d>1e-12 else 0.0

class CachedBMDataset(Dataset):
    def __init__(self, rows, cache, panel, q999, virtue_indices, mode):
        self.rows=rows; self.cache=cache; self.panel=panel; self.q=np.asarray(q999,np.float32)
        self.vi=list(virtue_indices); self.mode=mode; self.arrays={}
        count={'he-only':0,'he4':4,'he8':8,'he12':12}[mode]
        self.visible_indices=self.vi[:count]
        if mode!='he-only' and len(self.visible_indices)!=count:
            raise RuntimeError(f"{mode} requires {count} VirTues-supported markers; found {len(self.vi)}")
        if 0 in self.visible_indices: raise RuntimeError("DAPI must remain a target channel")
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]; sample=row['sample']
        if sample not in self.arrays:
            he=np.load(self.cache/row['he_file'],mmap_mode='r',allow_pickle=False)
            codex=np.load(self.cache/row['codex_file'],mmap_mode='r',allow_pickle=False)
            if he.ndim!=4 or he.shape[1:]!=(3,224,224) or he.dtype!=np.uint8:
                raise ValueError(f"Bad cached HE array for {sample}: {he.shape}, {he.dtype}")
            if codex.ndim!=4 or codex.shape[1:]!=(54,224,224) or codex.dtype!=np.uint8:
                raise ValueError(f"Bad cached CODEX array for {sample}: {codex.shape}, {codex.dtype}")
            self.arrays[sample]=(he,codex)
        hearr, codexarr=self.arrays[sample]; offset=int(row['offset'])
        he=np.asarray(hearr[offset],np.float32)/255.0
        raw=np.asarray(codexarr[offset],np.float32)
        scaled=np.clip(raw/np.maximum(self.q[:,None,None],1),0,1)*255.0
        visible=np.zeros(54,dtype=bool); visible[self.visible_indices]=True
        dapi=scaled[0]/255.0 if visible[0] else np.zeros((224,224),np.float32)
        he4=np.concatenate([he,dapi[None]],axis=0).astype(np.float32)
        if self.mode=='he-only': he4[3]=0.0
        target=(scaled/255.0*1.8-0.9).astype(np.float32)
        return {'he':torch.from_numpy(he4), 'codex':torch.from_numpy(scaled[self.vi].astype(np.uint8)),
                'visible':torch.from_numpy(visible), 'visible_virtues':torch.from_numpy(visible[self.vi]),
                'q999_virtues':torch.from_numpy(self.q[self.vi]), 'target':torch.from_numpy(target),
                'sample':sample, 'x':int(row['x']), 'y':int(row['y'])}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True)
    ap.add_argument('--cache',default=os.environ.get('VIPMAE_PATCH_CACHE','cache/bone_marrow'))
    ap.add_argument('--checkpoint',default=None)
    ap.add_argument('--out',required=True)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--mode',choices=['he-only','he4','he8','he12'],default='he4')
    ap.add_argument('--ablations',nargs='+',choices=['full','no_gate','no_query_attention','no_query_modulation'],default=['full','no_gate','no_query_attention','no_query_modulation'])
    ap.add_argument('--max-patches',type=int,default=None)
    a=ap.parse_args(); run=Path(a.run); cache=Path(a.cache)
    split=json.loads((run/'split.json').read_text())
    checkpoint=Path(a.checkpoint) if a.checkpoint else run/'best.pt'
    checkpoint_bytes=checkpoint.read_bytes(); checkpoint_hash=hashlib.sha256(checkpoint_bytes).hexdigest()
    state=torch.load(io.BytesIO(checkpoint_bytes),map_location='cpu',weights_only=False)
    mapping=[r for r in csv.DictReader((run/'marker_channel_mapping.csv').open()) if r['dataset_subset']=='Bone_Marrow_CODEX']
    mapping.sort(key=lambda r:int(r['target_index'])); panel=[r['target_marker'] for r in mapping]
    if len(panel)!=54 or panel[0]!='DAPI/Hoechst' or state.get('config',{}).get('panel')!=panel:
        raise RuntimeError('The checkpoint and 54-channel mapping report do not match')
    cache_meta=json.loads((cache/'metadata.json').read_text())
    if cache_meta.get('dataset')!='Bone_Marrow_CODEX' or int(cache_meta.get('selected_patch_count',0))!=18627:
        raise RuntimeError('Wrong or incomplete Bone Marrow cache')
    cache_panel=['DAPI/Hoechst' if n in ('DAPI','Hoechst','DAPI/Hoechst') else n for n in cache_meta['samples'][0]['channel_names']]
    if len(cache_panel)!=54 or any(cache_panel[i]!=panel[i] for i in range(54) if i!=1):
        raise RuntimeError('Cache channel order mismatch with checkpoint')
    if cache_panel[1] not in ('CD19','NPM1C'):
        raise RuntimeError(f'Unexpected channel 1 name: {cache_panel[1]}')
    with (cache/'patch_index.csv').open(newline='') as f: all_rows=list(csv.DictReader(f))
    test_samples=set(split['test_samples']); train_samples=set(split['train_samples'])
    if test_samples & train_samples: raise RuntimeError('Train/test sample overlap')
    rows=[r for r in all_rows if r['split']=='test']
    if len(rows)!=int(split['test_patches']) or {r['sample'] for r in rows}!=test_samples:
        raise RuntimeError('Cache test rows do not match the saved checkpoint split')
    train_keys={(r['sample'],r['x'],r['y']) for r in all_rows if r['split']=='train'}
    if any((r['sample'],r['x'],r['y']) in train_keys for r in rows): raise RuntimeError('Train/test patch overlap')
    runner.PANEL=panel
    runner.ALIASES.update({'cd11c':['cd11c'],'cd11b':['cd11b'],'cd141':['cd141'],
                           'sma':['sma','asma','alpha-sma','alphasma'],
                           'nakatpase':['nakatpase','na-k-atpase'],'na-k-atpase':['na-k-atpase','nakatpase'],
                           'cd3e':['cd3e','cd3']})
    pairs=runner.resolve_virtues_markers(EvalArgs); virtue_indices=[i for i,_ in pairs]
    if len(virtue_indices)<12: raise RuntimeError(f'Only {len(virtue_indices)} VirTues markers resolved')
    stats=json.loads((run/'train_stats.json').read_text()); q=stats['q999_by_subset'].get('Bone_Marrow_CODEX')
    if q is None or len(q)!=54: raise RuntimeError('Missing 54-channel q99.9 calibration')
    device=torch.device(a.device if torch.cuda.is_available() else 'cpu')
    virtues,channel_ids=load_virtues(EvalArgs,device,[n for _,n in pairs]); he_model,_=load_uni2h(EvalArgs,device)
    model=HistologyProteomicsModel(54,256,6,8,he_feature_dim=1536,sp_feature_dim=512).to(device)
    model.load_state_dict(state['model'],strict=True); model.eval(); he_model.eval()
    ds=CachedBMDataset(rows,cache,panel,q,virtue_indices,a.mode)
    total=len(ds) if a.max_patches is None else min(len(ds),a.max_patches)
    all_by={name:{m:[] for m in panel} for name in a.ablations}
    scored_by={name:{m:[] for m in panel} for name in a.ablations}
    patch_all={name:[] for name in a.ablations}; patch_scored={name:[] for name in a.ablations}; records=[]
    input_markers=[panel[i] for i in ds.visible_indices]; scored_indices=[i for i in range(54) if i not in ds.visible_indices]
    print(json.dumps({'event':'test_start','epoch':state['epoch'],'mode':a.mode,'device':str(device),
                      'test_patches':len(rows),'evaluating':total,'test_samples':sorted(test_samples),
                      'input_markers':input_markers,'channels':54,'dapi_included':True}),flush=True)
    with torch.inference_mode():
        for pos in range(total):
            b0=ds[pos]; he=b0['he'][None].to(device); visible=b0['visible'][None].to(device)
            hf=extract_uni2h(he_model,he[:,:3],device,False)
            if a.mode=='he-only': sf=torch.zeros((1,28,28,512),dtype=he.dtype,device=device)
            else: sf=runner.online_sp_features_batch(virtues,channel_ids,b0['codex'][None].to(device),
                    b0['visible_virtues'][None].to(device),b0['q999_virtues'][None].to(device),device)
            target=b0['target'].numpy(); record={'sample':b0['sample'],'x':b0['x'],'y':b0['y']}
            for name in a.ablations:
                pred=model(he,channel_mask=~visible.bool(),he_features=hf,sp_features=sf,
                           return_logits=True,ablation=name).float().cpu().numpy()[0]
                scores=[pcc(target[j],pred[j]) for j in range(54)]
                patch_all[name].append(float(np.mean(scores)))
                patch_scored[name].append(float(np.mean([scores[j] for j in scored_indices])))
                for j,value in enumerate(scores):
                    all_by[name][panel[j]].append(value)
                    if j in scored_indices: scored_by[name][panel[j]].append(value)
                    record[f'pcc_{name}_{panel[j]}']=value
                record[f'patch_macro_pcc_{name}_hidden']=patch_scored[name][-1]
            records.append(record)
            if (pos+1)%100==0 or pos+1==total: print(json.dumps({'progress':pos+1,'total':total}),flush=True)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=checkpoint_hash:
        raise RuntimeError('Checkpoint changed during testing')
    summaries={}
    for name in a.ablations:
        by_all={m:float(np.mean(v)) for m,v in all_by[name].items()}
        by_scored={m:float(np.mean(v)) for m,v in scored_by[name].items() if v}
        summaries[name]={'overall_pcc_all54':float(np.mean(list(by_all.values()))),
            'overall_pcc_excluding_inputs':float(np.mean(list(by_scored.values()))),
            'patch_macro_pcc_all54':float(np.mean(patch_all[name])),
            'patch_macro_pcc_excluding_inputs':float(np.mean(patch_scored[name])),
            'pcc_by_marker':by_all,'pcc_by_scored_marker':by_scored}
    result={'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_hash,'epoch':state['epoch'],'mode':a.mode,
            'test_patches':len(rows),'evaluated_patches':total,'test_samples':sorted(test_samples),
            'channels':54,'dapi_included':True,'visible_input_markers':input_markers,
            'ablations':a.ablations,
            'pcc_definition':'Per-patch pixel Pearson PCC; per-marker means across test patches; overall scores are unweighted marker macro means.',
            'variants':summaries,
            'overall_pcc_all54':summaries['full']['overall_pcc_all54'] if 'full' in summaries else None,
            'overall_pcc_excluding_inputs':summaries['full']['overall_pcc_excluding_inputs'] if 'full' in summaries else None,
            'patch_macro_pcc_all54':summaries['full']['patch_macro_pcc_all54'] if 'full' in summaries else None,
            'patch_macro_pcc_excluding_inputs':summaries['full']['patch_macro_pcc_excluding_inputs'] if 'full' in summaries else None,
            'pcc_by_marker':summaries['full']['pcc_by_marker'] if 'full' in summaries else None,
            'pcc_by_scored_marker':summaries['full']['pcc_by_scored_marker'] if 'full' in summaries else None}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2))
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
