#!/usr/bin/env python3
"""Stream aligned per-cell marker means, with fixed masks and per-run provenance."""
import argparse,csv,json,os,threading,contextlib,concurrent.futures
from pathlib import Path
import numpy as np
from common import *
def cell_means(image,mask,ids):
    if image.ndim!=3 or mask.shape!=image.shape[-2:]:raise ValueError('image/mask shape mismatch')
    out=[]
    for mid in ids:
        selected=mask==int(mid)
        if not selected.any():raise ValueError(f'Empty cell {mid}')
        out.append(image[:,selected].mean(axis=1,dtype=np.float64))
    return np.asarray(out,dtype=np.float32)
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--cells',required=True);p.add_argument('--kind',choices=['real','vipmae','gigatime','rosie','miphei'],required=True);p.add_argument('--checkpoint');p.add_argument('--calibration-dir');p.add_argument('--project',default=str(Path(__file__).with_name('project.json')));p.add_argument('--visible',nargs='*',default=[]);p.add_argument('--split',nargs='+',choices=SPLITS,default=list(SPLITS));p.add_argument('--device',default='cuda:0');p.add_argument('--window-batch',type=int,default=32);p.add_argument('--max-patches',type=int);p.add_argument('--out',required=True);a=p.parse_args()
    cfg,rows=load_bundle(a.manifest);cells=Path(a.cells);qc=load_json(cells/'mask_qc.json')
    if qc['support']!=[48,48,128,128]:raise ValueError('This comparison contract requires center128 support')
    if a.kind!='real' and not a.checkpoint:p.error('--checkpoint required for generated SP')
    out=Path(a.out)
    if out.exists():raise FileExistsError('Do not overwrite existing feature exports')
    out.parent.mkdir(parents=True,exist_ok=True)
    checkpoint_hash=sha256(a.checkpoint) if a.checkpoint else None
    adapter=None
    if a.kind!='real':
        from adapters import Adapter
        adapter=Adapter(a.kind,a.checkpoint,cfg,load_json(a.project),a.visible,a.device,a.window_batch).setup(a.calibration_dir)
        if sha256(a.checkpoint)!=checkpoint_hash:raise ValueError('Checkpoint changed during load; copy a stable snapshot first')
        recorded=adapter.ckcfg.get('split_samples')
        if recorded:
            for phase,ss in recorded.items():
                if phase in SPLITS and set(ss)!=set(cfg['split_samples'][phase]):raise ValueError('Model split differs from reference split')
    # Always obtain truth from the cached images, not separately normalized released expression tables.
    indices=marker_indices(cfg['panel'],cfg['common_classifier_panel']);cache=Cache(cfg['cache']);total=0;count=0
    selected=[r for r in rows if r['split'] in a.split and (cells/(r['patch_id']+'.npz')).is_file()]
    if a.max_patches:selected=selected[:a.max_patches]
    if not selected:raise ValueError('No prepared cell-mask patches for selected split')
    fields=['dataset','sample','split','patch_id','cell_id','label']+['m::'+canonical(x) for x in cfg['common_classifier_panel']]
    partial=out.with_name(out.name+'.partial')
    thread_state=threading.local()
    def extract_row(row):
        with np.load(cells/(row['patch_id']+'.npz'),allow_pickle=False) as z:
            mask=z['mask'][48:176,48:176];ids=z['cell_ids'];labels=z['labels']
        if adapter is None:
            if not hasattr(thread_state,'cache'):thread_state.cache=Cache(cfg['cache'])
            # One current sample per reader bounds memmap file descriptors.
            if row['sample'] not in thread_state.cache.arrays:thread_state.cache.arrays.clear()
            he,raw=thread_state.cache.read(row)
            image=reference_raw(cfg,row,raw)[indices,48:176,48:176]
        else:
            he,raw=cache.read(row);image=adapter.predict(row,he,raw)
        features=cell_means(image,mask,ids)
        if features.shape!=(len(ids),len(indices)) or not np.isfinite(features).all():raise ValueError('Invalid cell features')
        return row,ids,labels,features
    workers=max(1,min(8,int(os.environ.get('PHENOTYPE_IO_WORKERS','1')))) if adapter is None else 1
    with contextlib.ExitStack() as stack:
        f=stack.enter_context(partial.open('w',newline=''))
        pool=stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=workers)) if workers>1 else None
        results=pool.map(extract_row,selected) if pool else map(extract_row,selected)
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row,ids,labels,features in results:
            for i,mid in enumerate(ids):
                rec={k:row[k] for k in ['dataset','sample','split','patch_id']};rec.update(cell_id=str(mid),label=str(labels[i]));rec.update(dict(zip(fields[6:],features[i].tolist())));writer.writerow(rec)
            total+=len(ids);count+=1
            if count%10==0 or count==len(selected):print(json.dumps({'patches':count,'total':len(selected),'cells':total}),flush=True)
    partial.rename(out)
    save_json(str(out)+'.json',{'dataset':cfg['dataset'],'kind':a.kind,'feature_units':'raw cache intensity; generated q999 inverse-scaled; predicted normalized values clipped [0,1]','panel':cfg['common_classifier_panel'],'visible_markers':a.visible,'mask_qc_sha256':sha256(cells/'mask_qc.json'),'reference_split_sha256':cfg['split_sha256'],'checkpoint':a.checkpoint,'checkpoint_sha256':checkpoint_hash,'checkpoint_epoch':adapter.epoch if adapter else None,'split':a.split,'patches':count,'cells':total,'max_patches':a.max_patches,'common_support':[48,48,128,128],'warnings':cfg['warnings'],'model_training_protocol':adapter.ckcfg.get('training_protocol') if adapter else None,'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ['extract_features.py','adapters.py','common.py']}})
if __name__=='__main__':main()
