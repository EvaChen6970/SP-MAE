#!/usr/bin/env python3
"""Fit on train real SP, tune on validation real SP, freeze for paired test evaluation."""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score,balanced_accuracy_score,confusion_matrix,classification_report,
    accuracy_score,cohen_kappa_score,matthews_corrcoef,roc_auc_score,average_precision_score)
from common import *
KEY=['dataset','sample','cell_id']
def frame(path):
    d=pd.read_csv(path,dtype={'cell_id':str});meta=load_json(str(path)+'.json')
    if d.duplicated(KEY).any():raise ValueError('Duplicated biological cells')
    return d,meta
def matrix(d,cols):
    x=d[cols].to_numpy(np.float64)
    if not np.isfinite(x).all() or (x<0).any():raise ValueError('Require finite nonnegative raw marker means')
    return np.log1p(x)
def fit(a):
    data,meta=frame(a.real)
    if meta['kind']!='real':raise ValueError('Fit requires real-SP features')
    train=data[data.split=='train'];val=data[data.split=='validation']
    if train.empty or val.empty:raise ValueError('Require training and validation cells; never tune on test')
    if set(train['sample']) & set(val['sample']):raise ValueError('Sample split overlap')
    counts=train.label.value_counts();classes=sorted(counts[counts>=a.min_train_cells].index)
    if len(classes)<2:raise ValueError('Not enough supported training classes')
    train=train[train.label.isin(classes)];val=val[val.label.isin(classes)]
    if val.empty:raise ValueError('No validation cells with supported training labels')
    cols=['m::'+canonical(x) for x in a.markers] if a.markers else [x for x in data if x.startswith('m::')]
    if not cols or len(set(cols))!=len(cols):raise ValueError('Invalid feature selection')
    xx=matrix(train,cols);vv=matrix(val,cols);candidates=[];best=None
    from concurrent.futures import ThreadPoolExecutor
    import os,time
    def fit_candidate(c):
        started=time.time()
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=2000,random_state=0))
        model.fit(xx,train.label)
        pred=model.predict(vv);score=f1_score(val.label,pred,labels=classes,average='macro',zero_division=0)
        print(json.dumps({'candidate_C':c,'validation_macro_f1':float(score),'seconds':time.time()-started}),flush=True)
        return score,model,c
    jobs=max(1,min(4,int(os.environ.get('PHENOTYPE_FIT_JOBS','1'))))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        # Ordered results preserve the original C-order and tie-breaking rule.
        for score,model,c in pool.map(fit_candidate,[.01,.1,1.,10.]):
            candidates.append({'C':c,'validation_macro_f1':float(score)})
            if best is None or score>best[0]:best=(score,model,c)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'classifier.joblib').exists():raise FileExistsError('Classifier already exists')
    joblib.dump({'model':best[1],'features':cols,'classes':classes,'metadata':meta},out/'classifier.joblib')
    save_json(out/'fit.json',{'real_features':a.real,'real_features_sha256':sha256(a.real),'features':cols,'classes':classes,'min_train_cells':a.min_train_cells,'excluded_training_classes':counts[counts<a.min_train_cells].to_dict(),'train_cells':len(train),'validation_cells':len(val),'train_samples':sorted(train['sample'].unique()),'validation_samples':sorted(val['sample'].unique()),'C':best[2],'candidates':candidates,'fit_on':'train only; C selected by validation; no refit on test','mask_qc_sha256':meta['mask_qc_sha256'],'reference_split_sha256':meta['reference_split_sha256']})
def phenotype_metrics(y,pred,prob,classes):
    report=classification_report(y,pred,labels=classes,output_dict=True,zero_division=0)
    binary=np.asarray(y)[:,None]==np.asarray(classes)[None,:]
    curves={}
    for j,c in enumerate(classes):
        positives=int(binary[:,j].sum())
        if 0<positives<len(y):
            curves[c]={'auroc_ovr':float(roc_auc_score(binary[:,j],prob[:,j])),
                       'average_precision':float(average_precision_score(binary[:,j],prob[:,j]))}
        else:curves[c]={'auroc_ovr':None,'average_precision':None}
    def avg(k):
        vals=[v[k] for v in curves.values() if v[k] is not None]
        return float(np.mean(vals)) if vals else None
    kappa=float(cohen_kappa_score(y,pred))
    return {'accuracy':float(accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,labels=classes,average='macro',zero_division=0)),
            'weighted_f1':float(f1_score(y,pred,labels=classes,average='weighted',zero_division=0)),
            'micro_f1':float(f1_score(y,pred,labels=classes,average='micro',zero_division=0)),
            'precision_macro':float(report['macro avg']['precision']),
            'recall_macro':float(report['macro avg']['recall']),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'cohen_kappa':kappa if np.isfinite(kappa) else None,
            'matthews_corrcoef':float(matthews_corrcoef(y,pred)),
            'auroc_macro_ovr_present_classes':avg('auroc_ovr'),
            'auprc_macro_average_precision_present_classes':avg('average_precision'),
            'auprc_definition':'sklearn average_precision_score, not trapezoidal PR area; undefined single-class OVR omitted',
            'per_class_curves':curves,'per_class':report,
            'confusion_matrix':confusion_matrix(y,pred,labels=classes).tolist()}
def evaluate(a):
    obj=joblib.load(Path(a.classifier)/'classifier.joblib');fitmeta=load_json(Path(a.classifier)/'fit.json');model=obj['model'];cols=obj['features'];classes=obj['classes']
    real,rm=frame(a.real);gen,gm=frame(a.generated)
    for key in ['dataset','mask_qc_sha256','reference_split_sha256','common_support']:
        if rm[key]!=gm[key]:raise ValueError(f'Unpaired evaluation provenance: {key}')
    for key in ['mask_qc_sha256','reference_split_sha256']:
        if fitmeta[key]!=rm[key]:raise ValueError('Classifier reference contract mismatch')
    real=real[real.split=='test'].set_index(KEY);gen=gen[gen.split=='test'].set_index(KEY)
    if real.empty or set(real.index)!=set(gen.index):raise ValueError('Require identical nonempty test-cell sets; do not silently intersect')
    gen=gen.loc[real.index]
    if not real.label.equals(gen.label):raise ValueError('Test labels disagree')
    if set(real.reset_index()['sample']) & set(fitmeta['train_samples']+fitmeta['validation_samples']):raise ValueError('Test overlaps classifier fitting samples')
    xx=matrix(gen,cols)
    if a.condition=='hybrid':
        for name in gm['visible_markers']:
            c='m::'+canonical(name)
            if c in cols:xx[:,cols.index(c)]=matrix(real,[c])[:,0]
    prob=model.predict_proba(xx);real_prob=model.predict_proba(matrix(real,cols))
    if list(model.classes_)!=classes:raise ValueError('Classifier probability columns disagree with saved class order')
    pred=np.asarray(classes)[prob.argmax(1)];pred_real=np.asarray(classes)[real_prob.argmax(1)]
    truth=real.label.to_numpy();keep=real.label.isin(classes).to_numpy()
    if not keep.any():raise ValueError('No test labels supported by training')
    groups=real.reset_index()['sample'].to_numpy();by={}
    for group in sorted(set(groups)):
        take=(groups==group)&keep
        if not take.any():continue
        by[group]={'cells':int(take.sum()),'generated':phenotype_metrics(truth[take],pred[take],prob[take],classes),'real':phenotype_metrics(truth[take],pred_real[take],real_prob[take],classes)}
    res={'features':cols,'condition':a.condition,'kind':gm['kind'],'visible_markers':gm['visible_markers'],'classes':classes,'test_cells':int(keep.sum()),'all_test_cells':len(real),'unsupported_test_labels':real.loc[~keep,'label'].value_counts().to_dict(),'unsupported_policy':'Exclude from closed-set metrics, retain all cells and probabilities in prediction files','macro_f1_scope':'all training-supported classes, zero_division=0',
         'generated':phenotype_metrics(truth[keep],pred[keep],prob[keep],classes),'real_reference':phenotype_metrics(truth[keep],pred_real[keep],real_prob[keep],classes),'per_sample':by,'warnings':rm.get('warnings',[]),'uncertainty':'Metrics are computed on the supplied held-out specimen split; cell-level observations are not treated as independent samples.'}
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);save_json(out/'metrics.json',res)
    rec=real.reset_index()[KEY+['label']];rec['pred_real']=pred_real;rec['pred_generated']=pred;rec['label_supported']=keep
    rec.to_csv(out/'cell_predictions.csv',index=False)
    summaries=[];per_class=[]
    for name,stats in [('generated',res['generated']),('real_reference',res['real_reference'])]:
        summaries.append({'source':name,**{k:v for k,v in stats.items() if isinstance(v,(int,float)) or v is None}})
        for cls in classes:
            per_class.append({'source':name,'class':cls,**stats['per_class'][cls],**stats['per_class_curves'][cls]})
        pd.DataFrame(stats['confusion_matrix'],index=classes,columns=classes).to_csv(out/('confusion_matrix_'+name+'.csv'),index_label='true_class')
    pd.DataFrame(summaries).to_csv(out/'metrics_summary.csv',index=False)
    pd.DataFrame(per_class).to_csv(out/'per_class_metrics.csv',index=False)
    np.savez_compressed(out/'cell_probabilities.npz',classes=np.asarray(classes),sample=rec['sample'].to_numpy(str),cell_id=rec['cell_id'].to_numpy(str),truth=truth.astype(str),label_supported=keep,real_probabilities=real_prob,generated_probabilities=prob)
    save_json(out/'prediction_provenance.json',{'real_features':a.real,'generated_features':a.generated,'classifier':a.classifier,'classifier_sha256':sha256(Path(a.classifier)/'classifier.joblib'),'generated_metadata':gm})
    print(json.dumps({k:res[k] for k in ['kind','condition','test_cells','unsupported_test_labels']}),flush=True)
def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    f=s.add_parser('fit');f.add_argument('--real',required=True);f.add_argument('--out',required=True);f.add_argument('--markers',nargs='+');f.add_argument('--min-train-cells',type=int,default=30)
    e=s.add_parser('evaluate');e.add_argument('--classifier',required=True);e.add_argument('--real',required=True);e.add_argument('--generated',required=True);e.add_argument('--condition',choices=['generated','hybrid'],default='generated');e.add_argument('--out',required=True)
    a=p.parse_args();fit(a) if a.cmd=='fit' else evaluate(a)
if __name__=='__main__':main()
