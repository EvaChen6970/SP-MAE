#!/usr/bin/env python3
"""Exact UUID join to author labels, calibrated-coordinate QC, native polygon masks."""
import argparse,json,math,time
from pathlib import Path
import numpy as np,pandas as pd,tifffile,shapely
from shapely.geometry import shape
from common import *
from prepare_cells import interior_ids

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--labels-csv',required=True);p.add_argument('--qupath-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--exclude-train-sample',action='append',default=[]);a=p.parse_args()
 cfg,rows=load_bundle(a.manifest);out=Path(a.out);qupath_dir=Path(a.qupath_dir);labels_csv=Path(a.labels_csv)
 if out.exists() and any(out.iterdir()):raise FileExistsError(out)
 out.mkdir(parents=True,exist_ok=True)
 authors=pd.read_csv(labels_csv,dtype={'cell_id':str});samples={r['sample']:r for r in read_csv(Path(a.manifest)/'samples.csv')}
 metadata=[];audits=[];exclusions=[]
 for excluded in a.exclude_train_sample:
  selected=[r for r in rows if r['sample']==excluded]
  if not selected or any(r['split']!='train' for r in selected):raise ValueError('Only existing training samples can be excluded: '+excluded)
  exclusions.append({'sample':excluded,'split':'train','reason':'Source TIFF 10508x8925 differs from QuPath 10828x9106; coordinate transform unverified; no validation/test exclusion'})
 for sample in sorted(samples):
  if sample in a.exclude_train_sample:continue
  aliases=json.loads(os.environ.get('VIPMAE_SAMPLE_ALIASES','{}'));name=aliases.get(sample.removesuffix('.ome'),sample.removesuffix('.ome'));source=qupath_dir/(name+'.geojson');auditfile=source.with_suffix('.export.json')
  if not auditfile.exists():raise FileNotFoundError(auditfile)
  export=load_json(auditfile);features=load_json(source)['features'];labels=authors[authors['sample']==name].copy()
  if labels.cell_id.duplicated().any():raise ValueError('Duplicate author UUID')
  byid=labels.set_index('cell_id');uuids=[f['id'] for f in features]
  if len(set(uuids))!=len(uuids) or set(uuids)!=set(byid.index):raise ValueError('Source/label UUID set mismatch '+sample)
  md=export['sourceMetadata'];px=md['pixelCalibration']['pixelWidth']['value'];py=md['pixelCalibration']['pixelHeight']['value']
  with tifffile.TiffFile(samples[sample]['source_codex']) as tif:
   dims=tif.series[0].shape[-2:]
  if tuple(dims)!=(md['height'],md['width']):raise ValueError('Source image/project dimensions mismatch '+sample)
  objects={};bins={};errs=[];counts={}
  for mid,feature in enumerate(features,1):
   uid=feature['id'];rec=byid.loc[uid];geom=shape(feature['geometry'])
   if not geom.is_valid:raise ValueError('Invalid source polygon '+uid)
   c=geom.centroid;err=math.hypot(c.x-float(rec.centroid_x)/px,c.y+float(rec.centroid_y)/py);errs.append(err)
   label=str(rec.cell_type_figure);counts[label]=counts.get(label,0)+1
   if label=='excluded':continue
   if label in ['nan','unknown','unclassified']:raise ValueError('Undefined author label')
   bounds=geom.bounds;objects[mid]=(geom,label,uid,bounds)
   for by in range(math.floor(bounds[1]/224),math.floor(bounds[3]/224)+1):
    for bx in range(math.floor(bounds[0]/224),math.floor(bounds[2]/224)+1):bins.setdefault((bx,by),set()).add(mid)
  if max(errs)>.25:raise ValueError(f'UUID centroid calibration mismatch {sample}: max={max(errs)} px')
  selected=[r for r in rows if r['sample']==sample];used=set();bad_total=set();patchcount=0
  for row in selected:
   x,y=row['sp_x'],row['sp_y'];ids=set();mask=np.zeros((224,224),np.int32);bad=set()
   for by in range(y//224,(y+223)//224+1):
    for bx in range(x//224,(x+223)//224+1):ids.update(bins.get((bx,by),set()))
   for mid in sorted(ids):
    geom,label,uid,b=objects[mid]
    x0=max(x,int(math.floor(b[0])));x1=min(x+224,int(math.ceil(b[2])));y0=max(y,int(math.floor(b[1])));y1=min(y+224,int(math.ceil(b[3])))
    if x1<=x0 or y1<=y0:continue
    yy,xx=np.mgrid[y0:y1,x0:x1];inside=shapely.contains_xy(geom,xx+.5,yy+.5);view=mask[y0-y:y1-y,x0-x:x1-x]
    conflict=inside&(view>0)
    if conflict.any():bad.update(int(v) for v in np.unique(view[conflict]));bad.add(mid)
    view[inside]=mid
   bad_total.update(bad);keep=[]
   for v in interior_ids(mask):
    mid=int(v)
    if mid in used or mid in bad:continue
    geom,label,uid,b=objects[mid]
    if not (x+48<b[0] and y+48<b[1] and b[2]<x+175 and b[3]<y+175):continue
    keep.append(mid);used.add(mid)
    metadata.append({'dataset':'glioma','sample':sample,'split':row['split'],'patch_id':row['patch_id'],'cell_id':str(mid),'author_cell_uuid':uid,'label':label,'mask_path':str(out/(row['patch_id']+'.npz'))})
   if keep:
    np.savez_compressed(out/(row['patch_id']+'.npz'),mask=np.where(np.isin(mask,keep),mask,0),cell_ids=np.asarray([str(i) for i in keep]),labels=np.asarray([objects[i][1] for i in keep]));patchcount+=1
  audit={'sample':sample,'author_sample':name,'image_shape':list(dims),'source':str(source),'uuid_matched':len(features),'uuid_match_fraction':1.,'centroid_calibration':'author x in micrometers; author y inverted; QuPath native source pixels','max_centroid_error_pixels':float(max(errs)),'median_centroid_error_pixels':float(np.median(errs)),'source_sha256':sha256(source),'author_class_counts':counts,'retained_cells':len(used),'patches_with_cells':patchcount,'overlapping_polygon_ids':len(bad_total)}
  audits.append(audit);print(json.dumps(audit),flush=True)
 write_csv(out/'cells.csv',metadata,fields=['dataset','sample','split','patch_id','cell_id','author_cell_uuid','label','mask_path'])
 save_json(out/'mask_qc.json',{'qc':audits,'excluded_training_samples':exclusions,'support':[48,48,128,128],'provenance':'Author-provided QuPath cell polygons joined to phenotype labels by exact cell identifier','author_labels_sha256':sha256(labels_csv),'coordinate_reviewed':True,'cell_count':len(metadata),'boundary_policy':'whole polygon inside common support, pixel-center rasterization, overlapping cells excluded','source_aliases_supplied_at_runtime':bool(os.environ.get('VIPMAE_SAMPLE_ALIASES'))})
 print('COMPLETE',len(metadata),flush=True)
if __name__=='__main__':main()
