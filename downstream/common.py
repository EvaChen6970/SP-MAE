"""Shared explicit contracts for cell-phenotyping evaluation."""
from pathlib import Path
import csv, hashlib, json, re, os
import numpy as np
ROOT = Path(os.environ.get('VIPMAE_PROJECT_ROOT', str(Path(__file__).resolve().parents[1])))
SPLITS = ('train', 'validation', 'test')
def load_json(p):
    return json.loads(Path(p).read_text())
def save_json(p, obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(p)
def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read_csv(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def write_csv(p, rows, fields=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def canonical(s):
    s=re.sub(r'\s*\(C\d+\)\s*$', '', str(s), flags=re.I)
    s=re.sub('[^a-z0-9]','',s.lower())
    return {'dapihoechst':'dapi','hoechst':'dapi','cd3e':'cd3','cd8a':'cd8',
            'vimentin':'vim','podoplanin':'pdpn','ki67':'ki67','asma':'sma',
            'alphasma':'sma','cd279':'pd1'}.get(s,s)
def marker_indices(source, target):
    """Never silently select the first of duplicated marker names."""
    out=[]
    for name in target:
        hits=[i for i,x in enumerate(source) if canonical(x)==canonical(name)]
        if len(hits)!=1:raise ValueError(f'Marker {name!r} has {len(hits)} matches in source panel')
        out.append(hits[0])
    return out
def patch_id(dataset,sample,x,y):
    return hashlib.sha256(f'{dataset}|{sample}|{int(x)}|{int(y)}'.encode()).hexdigest()[:24]
def load_bundle(folder):
    folder=Path(folder)
    config=load_json(folder/'dataset.json');rows=read_csv(folder/'patches.csv')
    for r in rows:
        for k in ['offset','x','y','sp_x','sp_y','width','height']:r[k]=int(r[k])
    return config,rows
class Cache:
    def __init__(self, root):self.root=Path(root);self.arrays={}
    def read(self,row):
        sample=row['sample']
        if sample not in self.arrays:
            self.arrays[sample]=tuple(np.load(self.root/row[k],mmap_mode='r',allow_pickle=False) for k in ['he_file','codex_file'])
        h,c=self.arrays[sample];he=np.asarray(h[row['offset']]);raw=np.asarray(c[row['offset']])
        if he.shape==(224,224,3):he=he.transpose(2,0,1)
        if he.shape!=(3,224,224):raise ValueError(f'Unexpected H&E {he.shape}')
        he=he.astype(np.float32)/(np.iinfo(h.dtype).max if np.issubdtype(h.dtype,np.integer) else 1)
        return he,raw.astype(np.float32)
def reference_q(config,sample):
    return np.asarray(config['q999_by_sample'][sample],np.float32)
def reference_raw(config,row,raw):
    return raw[config['cache_indices_by_sample'][row['sample']]]
