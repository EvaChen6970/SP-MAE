#!/usr/bin/env python3
"""Map fixed source-space instances to cache patches. Never infer cell labels."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from common import *
def export_hnscc(manifest,source,out):
    cfg,_=load_bundle(manifest);split={s:k for k,ss in cfg['split_samples'].items() for s in ss}
    cols=['TMA_core_num','cell_id','x','y','cell_types_mediumres','CN_k15_n30_annot_combined','Tissue_type_fine']
    out=Path(out)
    if out.exists():raise FileExistsError('Use a fresh label export path')
    out.parent.mkdir(parents=True,exist_ok=True);first=True;n=0
    with out.open('w') as f:
        for chunk in pd.read_csv(source,usecols=cols,chunksize=100000,dtype={'TMA_core_num':str,'cell_id':str}):
            prefix=os.environ.get('HNSCC_SAMPLE_PREFIX','');chunk['sample']=prefix+chunk['TMA_core_num'].astype(str);chunk=chunk[chunk['sample'].isin(split)].copy()
            chunk=chunk.rename(columns={'cell_types_mediumres':'label','CN_k15_n30_annot_combined':'neighborhood'})
            chunk['split']=chunk['sample'].map(split);chunk['label_source']=str(source)
            chunk[['sample','cell_id','x','y','label','neighborhood','Tissue_type_fine','split','label_source']].to_csv(f,index=False,header=first);first=False;n+=len(chunk)
    save_json(str(out)+'.json',{'source':str(source),'rows':n,'coordinate_status':'unverified; compare coordinates to original images and masks','boundary_status':'no masks provided in CSV'})
    print('HNSCC cells',n,flush=True)
def interior_ids(mask, support=(48,48,128,128), min_pixels=9):
    """Keep entire instances lying strictly inside common ROI; no partial-cell means."""
    x,y,w,h=support;roi=mask[y:y+h,x:x+w]
    ids,counts=np.unique(roi,return_counts=True)
    border=np.unique(np.concatenate([roi[0],roi[-1],roi[:,0],roi[:,-1]]))
    return ids[(ids>0)&(counts>=min_pixels)&~np.isin(ids,border)]
def crop_mask(mask,x,y,w,h):
    if x<0 or y<0 or y+h>mask.shape[0] or x+w>mask.shape[1]:raise ValueError('Patch outside source mask')
    return np.asarray(mask[y:y+h,x:x+w],dtype=np.int64)
def build_instances(a):
    cfg,rows=load_bundle(a.manifest);samples=read_csv(Path(a.manifest)/'samples.csv')
    excluded=set(a.exclude_sample)
    if excluded & set(cfg['split_samples']['test']+cfg['split_samples']['validation']):
        raise ValueError('Cannot exclude locked validation/test samples')
    # A failed reference segmentation may be explicitly excluded from train/validation only.
    # Its evidence must be included in the registry, before evaluating generated images.
    registry=load_json(a.mask_registry)
    qc_excluded=set(getattr(a,'exclude_reference_qc_sample',[]))
    if qc_excluded & set(cfg['split_samples']['test']):raise ValueError('Reference-QC exclusion cannot drop locked test samples')
    for sample in qc_excluded:
        entry=registry.get(sample,{})
        if entry.get('status')!='failed_reference_segmentation':raise ValueError('Missing failed-reference evidence '+sample)
        q=entry['matching_qc']
        if q['matched_fraction']>=.5 and q['matched_cells']>=100:raise ValueError('Reference sample passed QC and cannot be excluded '+sample)
    rows=[r for r in rows if r['sample'] not in excluded|qc_excluded]
    cells=pd.concat([pd.read_csv(p,dtype={'cell_id':str}) for p in a.labels],ignore_index=True)
    if cells.duplicated(['sample','cell_id']).any():raise ValueError('Duplicate cell IDs; resolve before matching')
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use an empty cell-mask directory; avoid stale masks')
    out.mkdir(parents=True,exist_ok=True);metadata=[];qc=[]
    for sample in sorted({r['sample'] for r in rows}):
        selected=[r for r in rows if r['sample']==sample and (not a.split or r['split'] in a.split)]
        if not selected:continue
        if sample not in registry:raise ValueError(f'Missing mask registry entry: {sample}')
        entry=registry[sample]
        if entry.get('coordinate_frame')!='source_codex_pixels' or entry.get('reviewed') is not True:
            raise ValueError(f'Mask/coordinate QC not approved for {sample}')
        source=Path(entry['path'])
        mask=np.load(source,mmap_mode='r') if source.suffix=='.npy' else tifffile.memmap(source,mode='r')
        if mask.ndim!=2 or not np.issubdtype(mask.dtype,np.integer):raise ValueError('Expected 2-D integer instance mask')
        subset=cells[cells['sample']==sample].copy();subset['id_num']=pd.to_numeric(subset['cell_id'],errors='raise').astype(np.int64)
        if (subset['id_num']<=0).any():raise ValueError('Nonpositive cell ID')
        # Numeric correspondence tested at cell centroids; fail on likely frame/ID errors.
        xs=np.floor(subset.x).astype(int);ys=np.floor(subset.y).astype(int)
        inside=(xs>=0)&(ys>=0)&(xs<mask.shape[1])&(ys<mask.shape[0])
        hit=np.zeros(len(subset),bool);pos=np.flatnonzero(inside)
        hit[pos]=np.asarray(mask[ys.iloc[pos],xs.iloc[pos]])==subset['id_num'].iloc[pos].to_numpy()
        ratio=float(hit.mean()) if len(hit) else 0
        qc.append({'sample':sample,'labels':len(subset),'centroid_id_match':ratio,'mask':str(source)})
        if len(subset)==0 or ratio<a.min_centroid_match:raise ValueError(f'{sample}: mask/centroid match {ratio:.3f}; review coordinates and ID mapping')
        by_id=subset.loc[hit].set_index('id_num');owner=set()
        for row in selected[:a.max_patches] if a.max_patches else selected:
            patch=crop_mask(mask,row['sp_x'],row['sp_y'],224,224)
            ids=interior_ids(patch,tuple(a.support),a.min_pixels);keep=[];items=[]
            for mid in ids:
                if mid not in by_id.index or mid in owner:continue
                label=by_id.loc[mid]
                if pd.isna(label['label']) or str(label['label']).lower() in ['artifact','excluded','unknown','unclassified','nan']:continue
                # Each biological cell is assigned to at most one patch deterministically.
                owner.add(int(mid));keep.append(int(mid))
                items.append({'cell_id':str(mid),'label':str(label['label']),'x':float(label.x),'y':float(label.y)})
            if not items:continue
            filtered=np.where(np.isin(patch,keep),patch,0).astype(np.int64)
            np.savez_compressed(out/(row['patch_id']+'.npz'),mask=filtered,cell_ids=np.asarray([x['cell_id'] for x in items]),labels=np.asarray([x['label'] for x in items]))
            for item in items:metadata.append({**item,'dataset':cfg['dataset'],'sample':sample,'split':row['split'],'patch_id':row['patch_id'],'mask_path':str(out/(row['patch_id']+'.npz')),'mask_provenance':entry.get('provenance','reference_instances')})
        print('instances',sample,'patches',len(selected),'cells',len(owner),flush=True)
    write_csv(out/'cells.csv',metadata,fields=['cell_id','label','x','y','dataset','sample','split','patch_id','mask_path','mask_provenance'])
    save_json(out/'mask_qc.json',{'qc':qc,'support':a.support,'min_pixels':a.min_pixels,'boundary_policy':'whole cell inside common support; reject border-touching','coordinate_registry_sha256':sha256(a.mask_registry),'label_sources':[{'path':p,'sha256':sha256(p)} for p in a.labels],'cell_count':len(metadata),'excluded_training_samples':sorted(excluded),'excluded_reference_qc_samples':sorted(qc_excluded)})
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    h=sub.add_parser('hnscc');h.add_argument('--manifest',required=True);h.add_argument('--source',default=os.environ.get('HNSCC_ANNOTATION_CSV'));h.add_argument('--out',required=True)
    b=sub.add_parser('instances');b.add_argument('--manifest',required=True);b.add_argument('--exclude-sample',nargs='*',default=[]);b.add_argument('--exclude-reference-qc-sample',nargs='*',default=[]);b.add_argument('--labels',nargs='+',required=True);b.add_argument('--mask-registry',required=True);b.add_argument('--out',required=True);b.add_argument('--support',nargs=4,type=int,default=[48,48,128,128]);b.add_argument('--min-pixels',type=int,default=9);b.add_argument('--min-centroid-match',type=float,default=.95);b.add_argument('--max-patches',type=int);b.add_argument('--split',nargs='+',choices=SPLITS)
    a=p.parse_args()
    if a.cmd=='hnscc':export_hnscc(a.manifest,a.source,a.out)
    else:build_instances(a)
if __name__=='__main__':main()
