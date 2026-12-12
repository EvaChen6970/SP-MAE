#!/usr/bin/env python3
import argparse,json,os,sys,time,subprocess,traceback
from pathlib import Path
from common import *
from experiment_worker import aggregate,event
D=Path(__file__).resolve().parent
def run(script,*args):
 cmd=[sys.executable,'-u',str(D/script),*map(str,args)];print('COMMAND',cmd,flush=True);env=os.environ.copy()
 if script=='phenotype.py' and args and args[0]=='fit':env.setdefault('PHENOTYPE_FIT_JOBS','4')
 subprocess.run(cmd,check=True,env=env)
def main():
 p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--cells-ready',action='store_true');p.add_argument('--exclude-train-sample',action='append',default=[]);a=p.parse_args();E=Path(a.experiment);shared=E/'shared';cfg=load_json(E/'experiment.json')
 try:
  event(shared,'RUNNING','prepare_reference_cells',dataset=cfg['dataset'])
  if not a.cells_ready:
   if cfg['dataset']!='glioma':raise ValueError('HNSCC requires externally prepared estimated reference masks')
   run('prepare_glioma_author_cells.py','--manifest',cfg['manifest'],'--out',shared/'cells',*[v for name in a.exclude_train_sample for v in ('--exclude-train-sample',name)])
  qc=load_json(shared/'cells/mask_qc.json')
  if qc['support']!=[48,48,128,128] or qc['cell_count']<=0:raise ValueError('Invalid cell QC')
  event(shared,'RUNNING','extract_real_features',reference_cells=qc['cell_count'])
  run('extract_features.py','--manifest',cfg['manifest'],'--cells',shared/'cells','--kind','real','--out',shared/'real_features.csv')
  event(shared,'RUNNING','fit_train_only_classifier')
  run('phenotype.py','fit','--real',shared/'real_features.csv','--out',shared/'classifier','--min-train-cells','30')
  event(shared,'READY','classifier_ready',classifier=str(shared/'classifier'),real_features=str(shared/'real_features.csv'),mask_provenance=qc['provenance'])
  procs=[]
  for kind in cfg['models']:
   cmd=[sys.executable,'-u',str(D/'evaluate_saved_predictions.py'),'--experiment',str(E),'--model',kind]
   out=E/'models'/kind
   with (out/'phenotyping.log').open('w') as f:q=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
   (out/'phenotyping.pid').write_text(str(q.pid));procs.append((kind,q))
  failed=[]
  for kind,q in procs:
   if q.wait()!=0:failed.append(kind)
  if failed:raise RuntimeError('Model evaluations failed: '+','.join(failed))
  save_json(E/'phenotyping_complete.json',{'state':'COMPLETE','models':list(cfg['models']),'mask_provenance':qc['provenance'],'finished_unix':time.time()})
  current=load_json(E/'experiment.json');current['evaluation_preparation_pending']=False;save_json(E/'experiment.json',current)
  print('ALL_AVAILABLE_MODELS_COMPLETE',flush=True)
 except Exception as exc:
  event(shared,'FAILED','phenotyping_preparation_or_evaluation_error',error=str(exc),traceback=traceback.format_exc());raise
if __name__=='__main__':main()
