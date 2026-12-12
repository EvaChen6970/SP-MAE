#!/usr/bin/env python3
import json, random, re, sys, os, csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import tifffile
import zarr
import torch

REPO=str(Path(__file__).resolve().parents[1] / 'src')
ROOT=os.environ.get('VIPMAE_BM_MANIFEST_ROOT', 'data/bone_marrow')
def option(name, default):
    return sys.argv[sys.argv.index(name)+1] if name in sys.argv else default
RUN=Path(option('--out','runs/bone_marrow'))
PATCH_ROOT=Path(os.environ.get('VIPMAE_PATCH_CACHE','cache/bone_marrow'))
LEGACY=Path(os.environ.get('VIPMAE_REFERENCE_RUN','runs/reference'))

MANIFEST_SRC=Path(ROOT+'/manifest.json')
CACHE=RUN/'manifest_cache'; CACHE.mkdir(parents=True,exist_ok=True)

# Convert the filtered manifest to the format expected by the existing BM runner.
src=json.loads(MANIFEST_SRC.read_text())['datasets']['Bone_Marrow_CODEX']
by_sample=defaultdict(list)
for row in src['patches']:
    by_sample[row['sample']].append(row)
for sample,rows in by_sample.items():
    meta=next(x for x in src.get('samples',[]) if x.get('sample')==sample)
    pass
bm_manifest={}
for sample,rows in by_sample.items():
    bm_manifest[sample]={'group':'Bone_Marrow_CODEX','patches':rows}
(CACHE/'manifest.json').write_text(json.dumps(bm_manifest))

sys.path.insert(0,REPO)
from vipmae_final.training import runner_base as mod
base=mod

# Retain the checkpoint's exact 54 output positions, including nuclear channel 0.
reference_split=json.loads((LEGACY/'split.json').read_text())
PANEL=reference_split['panel']
assert len(PANEL)==54 and PANEL[0]=='DAPI/Hoechst'
raw_names=src['patches'][0]['channel_names']
cache_meta=json.loads((PATCH_ROOT/'metadata.json').read_text())
if cache_meta['dataset']!='Bone_Marrow_CODEX': raise ValueError('Wrong cache dataset')
cache_samples={r['sample']:r for r in cache_meta['samples']}
patch_index={}
with (PATCH_ROOT/'patch_index.csv').open(newline='') as f:
    for row in csv.DictReader(f):
        key=(row['sample'],int(row['x']),int(row['y']))
        if key in patch_index: raise ValueError('Duplicate cache coordinate')
        patch_index[key]=row
expected={(r['sample'],int(r['x']),int(r['y'])) for r in src['patches']}
if set(patch_index)!=expected or len(expected)!=18627: raise ValueError('Cache coverage mismatch')
for sample, info in cache_samples.items():
    names=['DAPI/Hoechst' if n in ('DAPI','Hoechst') else n for n in info['channel_names']]
    differences=[(i,a,b) for i,(a,b) in enumerate(zip(names,PANEL)) if a!=b]
    # Historical training used channel positions even for this documented cohort difference.
    if len(names)!=54 or any(i!=1 or a!='NPM1C' or b!='CD19' or False for i,a,b in differences):
        raise ValueError(f'Unexpected source channel order: {sample}: {differences}')
    for field in ('he_file','codex_file'):
        path=(PATCH_ROOT/info[field]).resolve()
        if path.parent!=PATCH_ROOT.resolve() or not path.is_file(): raise ValueError(f'Invalid cache path {path}')
    if differences: print(json.dumps({'event':'legacy_positional_channel_mapping','sample':sample,'differences':differences}),flush=True)
print(json.dumps({'patch_cache':str(PATCH_ROOT),'patches':len(patch_index),'outputs':54,'dapi_included':True}),flush=True)
mod.PANEL=PANEL; base.PANEL=PANEL
mod.BM_ROOT=CACHE
mod.load_bm_mpp=lambda sample,source: 0.5
mod.BM_SOURCE=Path(os.environ.get('VIPMAE_BM_SOURCE', 'data/bone_marrow/source'))
EMPTY_CRC=CACHE/'empty_crc_manifest.json'
EMPTY_CRC.write_text(json.dumps({'metadata':{'target_pixel_size_um':0.5,'source_pixel_size_um':0.5},'subsets':{}}))

# Direct source-channel mapping from the filtered manifest; no reduced common panel.
def build_maps():
    return {'Bone_Marrow_CODEX': {name:i for i,name in enumerate(PANEL)}}
mod.build_maps=build_maps
mod.load_maps=lambda crc_root,bm_source: build_maps()
mod.BM_ROOT=CACHE
mod.load_bm_mpp=lambda sample,source: 0.5

# The split manifest defines specimen-level train, validation, and test assignments.
def build_bm_items(manifest):
    out=[]
    for sample,meta in manifest.items():
        for offset,row in enumerate(meta['patches']):
            out.append({'kind':'bm','sample':sample,'subset':'Bone_Marrow_CODEX','offset':offset,**row})
    return out
base.build_bm_items=build_bm_items

def split_h10(items, seed, val_fraction=.1, test_fraction=.1):
    groups=[]
    for name in ('train','validation','test'):
        names=set(reference_split[name+'_samples'])
        selected=[r for r in items if r['sample'] in names]
        if len(selected)!=reference_split[name+'_patches']: raise ValueError('Checkpoint split mismatch')
        groups.append(selected)
    return tuple(groups)
base.split_by_sample=split_h10

# QPTIFF/registered HE direct dataset. Targets are q99.9-scaled only; no z-score.
class DirectBMDataset(torch.utils.data.Dataset):
    def __init__(self,items,bm_manifest,maps,stats,virtues_indices,train,seed,**kwargs):
        self.items=list(items); self.maps=maps; self.stats=stats; self.virtues_indices=list(virtues_indices)
        self.train=train; self.seed=seed; self.epoch=0; self.eval_task='fixed4'; self.arrays={}
    def __len__(self): return len(self.items)
    def set_epoch(self,e): self.epoch=e
    def _mask(self,index):
        rng=np.random.default_rng(self.seed+self.epoch*1000003+index*7919); v=np.zeros(len(PANEL),bool)
        eligible=np.array(self.virtues_indices,dtype=int); eligible=eligible[eligible>0]
        if self.train:
            n=int(rng.choice([4,8,12]))
            v[rng.choice(eligible,size=n,replace=False)]=True
        elif self.eval_task=='he_dapi': v[0]=True  # diagnostic mode only; training uses 4/8/12 proteins
        else: v[eligible[:int(self.eval_task.removeprefix('fixed'))]]=True
        return v
    def _read(self,item):
        row=patch_index[(item['sample'],int(item['x']),int(item['y']))]
        sample=item['sample']
        if sample not in self.arrays:
            he=np.load(PATCH_ROOT/row['he_file'],mmap_mode='r',allow_pickle=False)
            sp=np.load(PATCH_ROOT/row['codex_file'],mmap_mode='r',allow_pickle=False)
            n=cache_samples[sample]['patches']
            if he.shape!=(n,3,224,224) or sp.shape!=(n,54,224,224) or he.dtype!=np.uint8 or sp.dtype!=np.uint8:
                raise ValueError(f'Invalid cached arrays: {sample}')
            self.arrays[sample]=(he,sp)
        he,sp=self.arrays[sample]; off=int(row['offset'])
        return np.asarray(he[off]).transpose(1,2,0),np.asarray(sp[off],dtype=np.float32),np.ones(54,dtype=bool),{'sample':sample,'x':int(item['x']),'y':int(item['y'])}

    def __getitem__(self,index):
        item=self.items[index]; he,raw,_,_=self._read(item)
        q=np.asarray(self.stats['q999_by_subset']['Bone_Marrow_CODEX'],np.float32)
        scaled=np.clip(raw/np.maximum(q[:,None,None],1),0,1)*255
        if np.percentile(he,99.9)>512: he=np.clip(he*(255/65535),0,255)
        he=he.astype(np.float32)/255
        if self.train:
            rng=np.random.default_rng(self.seed+self.epoch*1000003+index); he=np.clip(he*rng.uniform(.9,1.1)+rng.uniform(-.04,.04),0,1)
            if rng.random()<.5: he=np.ascontiguousarray(he[:,::-1]); scaled=np.ascontiguousarray(scaled[:,:,::-1])
        visible=self._mask(index); nuclear=scaled[0]/255 if visible[0] else np.zeros((224,224),np.float32)
        target=scaled/255*1.8-.9; supervised=~visible; supervised[0]=False if visible[0] else supervised[0]
        return {'he':torch.from_numpy(np.concatenate([np.moveaxis(he,-1,0),nuclear[None]],0).astype(np.float32)),
                'codex':torch.from_numpy(scaled[self.virtues_indices].astype(np.uint8)),
                'visible':torch.from_numpy(visible),'visible_virtues':torch.from_numpy(visible[self.virtues_indices]),
                'q999_virtues':torch.from_numpy(q[self.virtues_indices]),'target':torch.from_numpy(target.astype(np.float32)),
                'supervised':torch.from_numpy(supervised),'sample':item['sample'],'subset':'Bone_Marrow_CODEX','x':item['x'],'y':item['y']}
base.MultiPatchDataset=DirectBMDataset
mod.MultiPatchDataset=DirectBMDataset

BM_WEIGHTS=None
# Calibrate intensity statistics from training and validation samples only.
def estimate_stats(items,bm_manifest,maps,out_path,seed,**kwargs):
    global BM_WEIGHTS
    stats=json.loads((LEGACY/'train_stats.json').read_text())
    if stats['panel']!=PANEL: raise ValueError('Calibration panel mismatch')
    BM_WEIGHTS=np.asarray(stats['marker_weights'],dtype=np.float32)
    Path(out_path).write_text(json.dumps(stats,indent=2))
    return stats
mod.estimate_stats=estimate_stats

# Replace the imported loss function used inside train_s main.
from vipmae_final.training import objectives as lossmod
def weighted_mse(logits,target,supervised,_weights):
    global BM_WEIGHTS
    if BM_WEIGHTS is None:
        stats_path=RUN/'train_stats.json'
        if stats_path.exists():
            BM_WEIGHTS=np.asarray(json.loads(stats_path.read_text()).get('marker_weights',np.ones(len(PANEL))),dtype=np.float32)
        else:
            BM_WEIGHTS=np.ones(len(PANEL),dtype=np.float32)
    mask_bool=supervised.bool()
    mask=mask_bool[:,:,None,None].to(logits.dtype)
    w=torch.as_tensor(BM_WEIGHTS,device=logits.device,dtype=logits.dtype)[None,:,None,None]
    denom=(mask*w).sum().clamp_min(1)*target.shape[-2]*target.shape[-1]
    mse=((logits-target).square()*mask*w).sum()/denom
    pred_flat=logits.flatten(2); target_flat=target.flatten(2)
    pred_centered=pred_flat-pred_flat.mean(dim=-1,keepdim=True)
    target_centered=target_flat-target_flat.mean(dim=-1,keepdim=True)
    corr=(pred_centered*target_centered).sum(dim=-1)/torch.sqrt(
        (pred_centered.square().sum(dim=-1)*target_centered.square().sum(dim=-1)).clamp_min(1e-12)
    )
    corr=torch.nan_to_num(corr,nan=0.0).clamp(-1.0,1.0)
    channel_weights=torch.as_tensor(BM_WEIGHTS,device=logits.device,dtype=logits.dtype)[None,:]
    pcc_denom=(mask_bool.to(logits.dtype)*channel_weights).sum().clamp_min(1.0)
    pcc_loss=((1.0-corr)*mask_bool.to(logits.dtype)*channel_weights).sum()/pcc_denom
    return mse+0.10*pcc_loss,mse
lossmod.loss=weighted_mse

# Preserve CLI arguments; add only missing defaults.
for flag,value in [('--out',str(RUN)),('--bm-root',str(CACHE)),('--crc-manifest',str(EMPTY_CRC)),('--crc-root',str(CACHE)),('--epochs','25'),('--patience','10'),('--batch-size','2'),('--seed','20261109'),('--device','cuda:0'),('--log-every-steps','100')]:
    if flag not in sys.argv: sys.argv.extend([flag,value])
if '--resume' in sys.argv:
    ck=torch.load(option('--resume',None),map_location='cpu',weights_only=False)
    if ck.get('config',{}).get('panel')!=PANEL: raise ValueError('Resume panel mismatch')
    for key in ('train_samples','validation_samples','test_samples'):
        if ck['config'].get(key)!=reference_split[key]: raise ValueError('Resume split mismatch')
    print(json.dumps({'event':'resume_checked','epoch':ck['epoch'],'next_epoch':ck['epoch']+1,'optimizer_saved':'optimizer' in ck}),flush=True)
    del ck
mod.main()
