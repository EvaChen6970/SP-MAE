#!/usr/bin/env python3
import argparse,time,traceback
from pathlib import Path
from common import *
from experiment_worker import aggregate,event,call
p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--model',required=True);a=p.parse_args();E=Path(a.experiment);out=E/'models'/a.model
try:
 cfg=load_json(E/'experiment.json');_,rows=load_bundle(cfg['manifest']);test=[r for r in rows if r['split']=='test']
 missing=[r['patch_id'] for r in test if not (out/'raw_predictions'/(r['patch_id']+'.npz')).is_file()]
 if missing:raise ValueError('Missing saved test predictions: '+str(len(missing)))
 event(out,'RUNNING','aggregate_cell_features',test_patches=len(test))
 features,n=aggregate(E,a.model)
 for cond in ['generated','hybrid']:
  event(out,'RUNNING','evaluate_phenotypes',condition=cond,test_cells=n)
  call('phenotype.py','evaluate','--classifier',E/'shared/classifier','--real',E/'shared/real_features.csv','--generated',features,'--condition',cond,'--out',out/'metrics'/cond)
 event(out,'COMPLETE','finished',test_patches=len(test),test_cells=n)
except Exception as exc:
 event(out,'FAILED','phenotyping_error',error=str(exc),traceback=traceback.format_exc());raise
