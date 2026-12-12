#!/usr/bin/env python3
"""Run a frozen-encoder ablation using the existing dataset and training workflow."""
import argparse,json,os,runpy,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['hnscc','glioma','bone_marrow'],required=True);p.add_argument('--memory-fraction',type=float,default=.50);a,rest=p.parse_known_args()
 if not 0<a.memory_fraction<=1:raise ValueError('Invalid GPU memory fraction')
 if '--out' not in rest:raise ValueError('--out required')
 out=Path(rest[rest.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)
 if (out/'last.pt').exists() or (out/'best.pt').exists():raise FileExistsError('Use a new run directory; do not overwrite completed training')
 for path in [R/'src',R/'benchmarks/baselines']:
  if str(path) not in sys.path:sys.path.insert(0,str(path))
 from export_vipmae_candidates import install_flash_attn_fallback
 install_flash_attn_fallback()
 import torch
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(a.memory_fraction,0)
 status={'state':'RUNNING','dataset':a.dataset,'pid':os.getpid(),'gpu_uuid':os.environ.get('CUDA_VISIBLE_DEVICES'),'memory_fraction':a.memory_fraction,'started_unix':time.time(),'command_arguments':rest};(out/'run_status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
 sys.argv=[str(Path(__file__)),*rest]
 try:
  if a.dataset=='hnscc':runpy.run_module('vipmae_final.data.s_biad1638',run_name='__main__')
  elif a.dataset=='glioma':runpy.run_module('vipmae_final.data.glioma',run_name='__main__')
  else:runpy.run_path(str(R/'workflows/bone_marrow_train.py'),run_name='__main__')
 except BaseException as exc:
  status.update(state='FAILED',error=str(exc),traceback=traceback.format_exc(),updated_unix=time.time());(out/'run_status.json').write_text(json.dumps(status,indent=2));raise
 status.update(state='COMPLETE',updated_unix=time.time());(out/'run_status.json').write_text(json.dumps(status,indent=2))
if __name__=='__main__':main()
