#!/usr/bin/env python3
"""Estimated reference cell ROIs: independent DAPI nuclei + bounded expansion.
Not released/manual whole-cell segmentation. No phenotype labels or generated SP
are used by the segmentation or centroid matching algorithms.
"""
import os,sys,json,time,argparse,multiprocessing,concurrent.futures
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'tools/segmentation_python'))
os.environ['CELLPOSE_LOCAL_MODELS_PATH']=str(D/'tools/cellpose_models')
import numpy as np,pandas as pd,tifffile
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from skimage.measure import regionprops_table
from common import *
MODEL=None

def init_worker():
 global MODEL
 import torch
 from cellpose import models
 torch.set_num_threads(2)
 assignment=[int(x) for x in os.environ.get('HNSCC_WORKER_GPU_ASSIGNMENT','0').split(',')]
 index=assignment[(multiprocessing.current_process()._identity[0]-1)%len(assignment)]
 torch.cuda.set_device(index);torch.cuda.set_per_process_memory_fraction(float(os.environ.get('HNSCC_GPU_MEMORY_FRACTION','.21')),index)
 MODEL=models.Cellpose(gpu=True,model_type='nuclei',device=torch.device('cuda:'+str(index)))
 print('WORKER_READY',os.getpid(),'device',index,flush=True)

def segment(job):
 sample,source,records,outroot=job;t=time.time();out=Path(outroot);report_path=out/(sample+'.qc.json')
 if report_path.exists():return load_json(report_path)
 table=pd.DataFrame(records);xy=table[['x','y']].to_numpy(float);ids=table.cell_id.astype(np.int64).to_numpy()
 with tifffile.TiffFile(source) as tif:
  dapi=tif.pages[0].asarray();resolution=tif.pages[0].tags['XResolution'].value;pixel_size_um=resolution[1]/resolution[0]
 if dapi.ndim!=2:raise ValueError('Expected DAPI 2D')
 if not ((xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<dapi.shape[1])&(xy[:,1]<dapi.shape[0])).all():raise ValueError('Author coordinates outside source '+sample)
 pilot=D/'resource_audit_20261202/hnscc_pilot'/(sample+'_nuclei.npy')
 if pilot.exists() and (pilot.parent/'report.json').exists():nuc=np.load(pilot);diam=load_json(pilot.parent/'report.json')['estimated_diameter']
 else:
  nuc,_,_,diam=MODEL.eval(dapi,channels=[0,0],diameter=None,batch_size=32,flow_threshold=.4,cellprob_threshold=0.)
 if nuc.shape!=dapi.shape:raise ValueError('Segmentation/source shape mismatch')
 np.save(out/(sample+'.nuclei.npy'),nuc.astype(np.int32))
 props=regionprops_table(nuc,properties=['label','centroid','area']);centers=np.stack([props['centroid-1'],props['centroid-0']],1)
 if len(centers)<2:raise ValueError('Insufficient nuclei '+sample)
 dist,nearest=cKDTree(centers).query(xy,k=2);reverse=cKDTree(xy).query(centers,k=1)[1]
 accepted=(dist[:,0]<=10)&(reverse[nearest[:,0]]==np.arange(len(xy)))&((dist[:,1]-dist[:,0])>=3)
 # Expand ALL independently segmented nuclei by at most 10 source pixels.
 # Unmatched nuclei retain territories until final ID remapping.
 distance,indices=ndi.distance_transform_edt(nuc==0,return_indices=True)
 expanded=np.where(distance<=10,nuc[tuple(indices)],0)
 lut=np.zeros(int(nuc.max())+1,np.int64);lut[np.asarray(props['label'])[nearest[accepted,0]]]=ids[accepted]
 cells=lut[expanded].astype(np.int32)
 hits=cells[np.floor(xy[:,1]).astype(int),np.floor(xy[:,0]).astype(int)]==ids
 keep=accepted&hits
 # Drop disputed objects entirely, rather than changing their boundaries to force matches.
 if (accepted&~hits).any():cells[np.isin(cells,ids[accepted&~hits])]=0
 frac=float(keep.mean())
 report={'sample':sample,'source_codex':source,'tiff_pixel_size_um':pixel_size_um,'shape':list(dapi.shape),'nuclei':len(centers),'estimated_nuclear_diameter_pixels':float(diam),'author_cells':len(table),'mutual_unique_centroid_matches':int(accepted.sum()),'matched_cells':int(keep.sum()),'matched_fraction':frac,'dropped_centroid_outside_estimated_cell':int((accepted&~hits).sum()),'matched_distance_quantiles_pixels':np.quantile(dist[keep,0],[.5,.9,.99]).tolist() if keep.any() else [],'unmatched_by_author_label':table.loc[~keep,'label'].value_counts().to_dict(),'seconds':time.time()-t,'method':'independent Cellpose nuclei; mutual nearest centroid <=10px and second-nearest distance margin >=3px; nonoverlap nuclear expansion <=10px; retain centroid-consistent matches','provenance':'estimated_reference_cell_masks_not_author_masks','centroid_id_check_scope':'construction consistency only; independent segmentation-to-author matching statistics reported separately'}
 if frac<.5 or keep.sum()<100:raise ValueError('Low matching coverage; review needed '+json.dumps(report))
 np.save(out/(sample+'.cells.npy'),cells);table.loc[keep].to_csv(out/(sample+'.matched.csv'),index=False)
 save_json(report_path,report);return report

def main():
 p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--finish-existing',action='store_true');p.add_argument('--exclude-qc-sample',action='append',default=[]);a=p.parse_args();E=Path(a.experiment);cfg=load_json(E/'experiment.json');out=E/'shared/estimated_reference';out.mkdir(parents=True,exist_ok=True)
 samples=read_csv(Path(cfg['manifest'])/'samples.csv');labels=pd.read_csv(D/'labels/hnscc/cells.csv',usecols=['sample','cell_id','x','y','label','split'],dtype={'cell_id':str})
 excluded=set(a.exclude_qc_sample);failed_qc={}
 manifest_cfg=load_json(Path(cfg['manifest'])/'dataset.json')
 if excluded & set(manifest_cfg['split_samples']['test']):raise ValueError('Cannot exclude locked test samples')
 for sample in excluded:
  report=load_json(out/(sample+'.failed_qc.json'))
  if report['matched_fraction']>=.5 and report['matched_cells']>=100:raise ValueError('Cannot exclude QC-passing sample '+sample)
  failed_qc[sample]=report
 samples=[s for s in samples if s['sample'] not in excluded]
 jobs=[(s['sample'],s['source_codex'],labels[labels['sample']==s['sample']].to_dict('records'),str(out)) for s in samples]
 jobs.sort(key=lambda j: j[0])
 save_json(E/'shared/status.json',{'state':'RUNNING','phase':'estimate_reference_cell_masks','updated_unix':time.time(),'protocol':'independent DAPI segmentation + unambiguous centroid matching; estimated masks'})
 protocol={'provenance':'estimated_reference_cell_masks_not_author_masks','segmenter':'Cellpose 3.1.1.1 pretrained nuclei','model_sha256':sha256(D/'tools/cellpose_models/nucleitorch_0'),'input':'real source DAPI only; no phenotype label or generated SP used','diameter':'Cellpose pretrained size estimator per source image','cell_expansion_pixels':10,'pixel_size_um':'use per-image TIFF calibration; public study description differs','max_centroid_distance_pixels':10,'min_second_nearest_distance_margin_pixels':3,'minimum_per_sample_matching_fraction':.5,'parameters_fixed_before_test_evaluation':True}
 save_json(out/'protocol.json',protocol)
 reports=[];ctx=multiprocessing.get_context('spawn')
 if a.finish_existing:
  for job in jobs:
   r=load_json(out/(job[0]+'.qc.json'))
   if r['matched_fraction']<.5 or r['matched_cells']<100:raise ValueError('Existing sample failed original matching gates: '+job[0])
   if not (out/(job[0]+'.cells.npy')).exists() or not (out/(job[0]+'.matched.csv')).exists():raise ValueError('Incomplete sample artifacts '+job[0])
   reports.append(r)
 else:
  failures=[]
  with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=ctx,initializer=init_worker) as pool:
   futures={pool.submit(segment,job):job[0] for job in jobs}
   for fut in concurrent.futures.as_completed(futures):
    try:r=fut.result()
    except Exception as exc:
     failures.append({'sample':futures[fut],'error':repr(exc)});print('SAMPLE_FAILED',json.dumps(failures[-1]),flush=True);continue
    reports.append(r);print('SAMPLE_COMPLETE',json.dumps(r),flush=True);save_json(out/'progress.json',{'completed':len(reports),'total':len(jobs),'last_sample':r['sample'],'updated_unix':time.time()})
  if failures:save_json(out/'failed_samples.json',failures);raise RuntimeError('Failed samples: '+json.dumps(failures))
 table=pd.concat([pd.read_csv(out/(s['sample']+'.matched.csv'),dtype={'cell_id':str}) for s in samples],ignore_index=True);table.to_csv(out/'matched_labels.csv',index=False)
 registry={r['sample']:{'path':str(out/(r['sample']+'.cells.npy')),'coordinate_frame':'source_codex_pixels','reviewed':True,'provenance':'estimated Cellpose DAPI nuclei with <=10 source pixels expansion; author labels matched by mutual nearest centroid','matching_qc':r} for r in reports};registry.update({sample:{'status':'failed_reference_segmentation','reviewed':False,'matching_qc':q} for sample,q in failed_qc.items()});save_json(out/'mask_registry.json',registry);save_json(out/'matching_qc.json',{'protocol':protocol,'samples':reports,'author_cells':sum(r['author_cells'] for r in reports),'matched_cells':len(table),'excluded_non_test_reference_qc':failed_qc})
 import subprocess
 cmd=[sys.executable,'-u',str(D/'prepare_cells.py'),'instances','--manifest',cfg['manifest'],'--labels',str(out/'matched_labels.csv'),'--mask-registry',str(out/'mask_registry.json'),'--out',str(E/'shared/cells')]
 if excluded:cmd+=['--exclude-reference-qc-sample',*sorted(excluded)]
 subprocess.run(cmd,check=True)
 qcpath=E/'shared/cells/mask_qc.json';qc=load_json(qcpath);qc.update(provenance='estimated_reference_cell_masks_not_author_masks',segmentation_protocol=protocol,independent_matching_qc_sha256=sha256(out/'matching_qc.json'));save_json(qcpath,qc)
 # Disclose the changed reference-mask protocol in all feature/metric metadata.
 manifest=Path(cfg['manifest'])/'dataset.json';m=load_json(manifest);warning='HNSCC uses estimated reference masks: independent real-DAPI Cellpose nuclei expanded <=10 source pixels and matched to author cell centroids; not released or manually validated whole-cell masks. Metrics conditional on unambiguous matched cells.'
 if warning not in m['warnings']:m['warnings'].append(warning)
 if excluded:
  exclusion_warning='Reference segmentation QC exclusions (non-test only, before phenotype scores): '+','.join(sorted(excluded))+'; failed original matching coverage gate (>=50% and >=100 cells). All locked test samples retained.'
  if exclusion_warning not in m['warnings']:m['warnings'].append(exclusion_warning)
 save_json(manifest,m)
 subprocess.run([sys.executable,'-u',str(D/'finish_phenotyping.py'),'--experiment',str(E),'--cells-ready'],check=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  import traceback
  print('FAILED',traceback.format_exc(),flush=True)
  E=Path(sys.argv[sys.argv.index('--experiment')+1]);save_json(E/'shared/status.json',{'state':'FAILED','phase':'estimated_reference_preparation','error':str(exc),'traceback':traceback.format_exc(),'updated_unix':time.time()});raise
