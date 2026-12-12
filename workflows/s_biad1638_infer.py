from __future__ import annotations
import os, argparse, csv, hashlib, io, json, sys
from pathlib import Path
import numpy as np
import torch
REPO = Path(__file__).resolve().parents[1] / 'src'
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from vipmae_final.data import s_biad1638 as ev
from vipmae_final.data import s_biad1638 as task
from vipmae_final.training import runner_base as runner

def pcc(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    a -= a.mean(); b -= b.mean(); den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / den) if np.isfinite(den) and den > 1e-12 else 0.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True); ap.add_argument('--checkpoint', default=None); ap.add_argument('--device', default='cuda:0'); ap.add_argument('--mode', choices=['he-only', 'he4', 'he8', 'he12'], default='he4'); ap.add_argument('--max-patches', type=int, default=None); ap.add_argument('--ablations', nargs='+', choices=['full','no_gate','no_query_attention','no_query_modulation'], default=['full','no_gate','no_query_attention','no_query_modulation']); args = ap.parse_args()
    run = Path(args.run); out = Path(args.out); split = json.loads((run / 'split.json').read_text())
    ckpt = Path(args.checkpoint) if args.checkpoint else run / 'best.pt'; digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    state = torch.load(io.BytesIO(ckpt.read_bytes()), map_location='cpu', weights_only=False)
    if state.get('epoch') is None or state.get('epoch') < 1: raise RuntimeError(f"Invalid checkpoint epoch: {state.get('epoch')}")
    if state.get('config', {}).get('panel') != task.PANEL: raise RuntimeError('checkpoint panel mismatch')
    if state.get('config', {}).get('seed') != split.get('seed'): raise RuntimeError('checkpoint seed mismatch')
    # Initialize the Final dataset globals and the completed local SSD patch cache.
    task.MANIFEST = Path(os.environ.get('VIPMAE_HNSCC_MANIFEST','data/hnscc/manifest.json'))
    task.OUTPUT_DIR = run
    manifest = task.load_manifest()
    task.ALL_ITEMS = task.make_items(manifest)
    task.SOURCE_MAPS = task.sample_maps(task.ALL_ITEMS)
    task.load_patch_cache()
    task.STATS = json.loads((run / 'train_stats.json').read_text())
    runner.PANEL = task.PANEL
    class EvalArgs:
        vipmae_repo = os.environ.get('VIPMAE_EXTERNAL_REPO', str(Path(__file__).resolve().parents[1] / 'src'))
        virtues_root = os.environ.get('VIRTUES_ROOT')
        virtues_config = os.environ.get('VIRTUES_CONFIG')
        virtues_weights = os.environ.get('VIRTUES_WEIGHTS')
        marker_map = os.environ.get('VIRTUES_MARKER_MAP')
        marker_embeddings = os.environ.get('VIRTUES_MARKER_EMBEDDINGS')
        virtues_cache = os.environ.get('VIPMAE_VIRTUES_CACHE','.cache/vipmae/virtues')
        uni2h_checkpoint = os.environ.get('UNI2H_CHECKPOINT')
        lora_rank = 0
        lora_alpha = 16.0
        lora_dropout = 0.05
    task.ORIGINAL_RESOLVER = runner.resolve_virtues_markers
    runner.resolve_virtues_markers = task.resolve_virtues
    train_names=set(split['train_samples']); val_names=set(split['validation_samples']); test_names=set(split['test_samples'])
    overlaps={'train_validation':sorted(train_names & val_names), 'train_test':sorted(train_names & test_names), 'validation_test':sorted(val_names & test_names)}
    if any(overlaps.values()): raise RuntimeError(f'sample split overlap: {overlaps}')
    items=list(task.ALL_ITEMS); test=[x for x in items if x['sample'] in test_names]
    train_keys={(x['sample'],int(x['x']),int(x['y'])) for x in items if x['sample'] in train_names}
    test_keys={(x['sample'],int(x['x']),int(x['y'])) for x in test}; patch_overlap=train_keys & test_keys
    if patch_overlap: raise RuntimeError(f'train/test patch overlap count={len(patch_overlap)}')
    if len(test)!=int(split['test_patches']): raise RuntimeError(f'test patch count mismatch: {len(test)}')
    if sorted({x['sample'] for x in test})!=sorted(test_names): raise RuntimeError('test sample list mismatch')
    pairs=runner.resolve_virtues_markers(EvalArgs); indices=[i for i,_ in pairs]
    device=torch.device(args.device if torch.cuda.is_available() else 'cpu')
    from vipmae_final.features.foundation_models import extract_uni2h, load_uni2h, load_virtues
    from vipmae_final.models.histology_proteomics import HistologyProteomicsModel
    virtues,channel_ids=load_virtues(EvalArgs,device,[n for _,n in pairs]); he_model,_=load_uni2h(EvalArgs,device)
    model=HistologyProteomicsModel(len(task.PANEL),256,6,8,he_feature_dim=1536,sp_feature_dim=512).to(device)
    model.load_state_dict(state['model'],strict=True); model.eval(); he_model.eval()
    ds=task.GliomaDataset(test,{}, {},task.STATS,indices,False,int(split['seed']))
    ds.eval_task={'he4':'fixed4','he8':'fixed8','he12':'fixed12'}.get(args.mode,'fixed4')
    values={z:{m:[] for m in task.PANEL} for z in args.ablations}; patch_means={z:[] for z in args.ablations}; hidden_patch_means={z:[] for z in args.ablations}; rows=[]
    visible_names=[]
    hidden_names=None
    total_eval=len(ds) if args.max_patches is None else min(len(ds),args.max_patches)
    with torch.inference_mode():
        for pos in range(total_eval):
            b0=ds[pos]; b={k:(v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k,v in b0.items()}
            he=b['he'].to(device).clone(); visible=b['visible'].to(device); hf=extract_uni2h(he_model,he[:,:3],device,False)
            if args.mode == 'he-only':
                he[:,3]=0; visible=torch.zeros_like(visible); sf=torch.zeros((1,28,28,512),dtype=he.dtype,device=device)
            else:
                sf=runner.online_sp_features_batch(virtues,channel_ids,b['codex'].to(device),b['visible_virtues'].to(device),b['q999_virtues'].to(device),device)
                if hidden_names is None:
                    visible_names=[task.PANEL[i] for i in torch.nonzero(b['visible'][0],as_tuple=False).flatten().tolist()]
                    hidden_names=[m for m in task.PANEL if m not in visible_names]
            if hidden_names is None: hidden_names=list(task.PANEL)
            target=b['target'].numpy()[0]; record={'sample':b['sample'][0],'x':int(b['x'][0]),'y':int(b['y'][0])}
            for z in args.ablations:
                pred=model(he,channel_mask=~visible.bool(),he_features=hf,sp_features=sf,return_logits=True,ablation=z).float().cpu().numpy()[0]; scores=[pcc(target[i],pred[i]) for i in range(len(task.PANEL))]
                patch_means[z].append(float(np.mean(scores))); hidden_patch_means[z].append(float(np.mean([v for m,v in zip(task.PANEL,scores) if m in hidden_names])))
                for m,v in zip(task.PANEL,scores): values[z][m].append(v); record[f'pcc_{z}_{m}']=v
                record[f'patch_macro_pcc_{z}_hidden']=hidden_patch_means[z][-1]
            rows.append(record)
            if (pos+1)%100==0 or pos+1==total_eval: print(json.dumps({'progress':pos+1,'total':len(ds)}),flush=True)
    if hashlib.sha256(ckpt.read_bytes()).hexdigest()!=digest: raise RuntimeError('checkpoint changed during evaluation')
    variants={}
    for z in args.ablations:
        by_marker={m:float(np.mean(v)) for m,v in values[z].items()}
        variants[z]={'patch_macro_pcc_mean_all46':float(np.mean(patch_means[z])),'patch_macro_pcc_mean_hidden':float(np.mean(hidden_patch_means[z])),'marker_macro_pcc_mean_all46':float(np.mean(list(by_marker.values()))),'marker_macro_pcc_mean_hidden':float(np.mean([by_marker[m] for m in hidden_names])),'pcc_by_marker':by_marker}
    result={'mode':args.mode,'ablations':args.ablations,'checkpoint':str(ckpt),'checkpoint_sha256':digest,'epoch':state['epoch'],'test_patches':len(test),'evaluated_patches':total_eval,'test_samples':sorted(test_names),'sample_split_overlap':overlaps,'train_test_patch_overlap_count':len(patch_overlap),'input_markers':visible_names,'hidden_markers':hidden_names,'visible_marker_count':len(visible_names),'pcc_definition':'Per-patch pixel Pearson PCC, then average across test patches per marker. Total PCC is the unweighted macro mean across marker means.','variants':variants}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result,indent=2))
    metrics_csv=out.with_suffix('.csv')
    with metrics_csv.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
