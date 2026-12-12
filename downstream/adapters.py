"""Inference adapters: preserve each trained model's own normalization and FOV."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import *
BASE=ROOT/'benchmarks/baselines'
for p in [BASE,ROOT/'src',Path(os.environ.get('VIPMAE_EXTERNAL_REPO', str(ROOT / 'src')))]:
    if str(p) not in sys.path:sys.path.insert(0,str(p))

def resize(x,size):return F.interpolate(x,size=(size,size),mode='bilinear',align_corners=False)
def load_weights(path):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if 'model' not in state:raise ValueError('Expected task checkpoint with model/config, not foundation weights')
    return state

def foundation_args(project):
    a=SimpleNamespace(**project['foundation'])
    # Existing adapter supplies equivalent PyTorch SDPA if flash_attn is absent.
    from export_vipmae_candidates import install_flash_attn_fallback
    install_flash_attn_fallback()
    sys.path.insert(0,a.virtues_root)
    return a

class Adapter:
    """Returns common-support raw-intensity predictions in common marker order."""
    def __init__(self,kind,checkpoint,cfg,project,visible,device='cuda:0',window_batch=32):
        self.kind=kind;self.cfg=cfg;self.device=torch.device(device);self.visible=list(visible);self.window_batch=window_batch
        self.common=cfg['common_classifier_panel'];self.state=load_weights(checkpoint);self.ckcfg=self.state.get('config',{});self.epoch=self.state.get('epoch')
        self.model_dir=Path(checkpoint).parent
        # Root best snapshots may be copied: caller must provide --calibration-dir.
        self.checkpoint=checkpoint
        if self.ckcfg.get('dataset') not in (None,cfg['dataset']):raise ValueError('Checkpoint dataset mismatch')
        self.panel=self.ckcfg.get('panel')
        if not self.panel:raise ValueError('Checkpoint has no panel metadata')
        self.vis=marker_indices(self.panel,self.visible)
        self.common_ids=marker_indices(self.panel,self.common)
        self.weights=self.state['model']
        self.project=project
    def setup(self,calibration_dir=None):
        cfg=self.cfg;device=self.device;kind=self.kind;state=self.weights
        recorded=self.ckcfg.get('split_samples')
        if recorded is None and all(k+'_samples' in self.ckcfg for k in SPLITS):
            recorded={k:self.ckcfg[k+'_samples'] for k in SPLITS}
        if recorded is None:
            sidecar=Path(calibration_dir or self.model_dir)/'split.json'
            if sidecar.is_file():
                blob=load_json(sidecar)
                recorded=blob if all(k in blob for k in SPLITS) else {k:blob.get(k+'_samples') for k in SPLITS}
        if not recorded or any(recorded.get(k) is None for k in SPLITS):
            raise ValueError('Checkpoint split provenance absent; supply verified original split.json with calibration-dir')
        for phase in SPLITS:
            if set(recorded[phase])!=set(cfg['split_samples'][phase]):raise ValueError('Checkpoint split differs from locked reference: '+phase)
        self.split_verified=True
        if kind=='vipmae':
            if self.panel!=cfg['panel']:raise ValueError('ViP-MAE panel not equal to locked run panel')
            from vipmae_final.training import runner_base as runner
            from vipmae_final.features.foundation_models import load_virtues,load_uni2h
            from vipmae_final.models.histology_proteomics import HistologyProteomicsModel
            self.fargs=foundation_args(self.project);runner.PANEL=self.panel
            runner.ALIASES.update({'cd3e':['cd3e','cd3'],'vim':['vim','vimentin'],'pdpn':['pdpn','podoplanin']})
            pairs=runner.resolve_virtues_markers(self.fargs);self.vi=[i for i,_ in pairs]
            if set(self.vis)-set(self.vi):raise ValueError('Visible marker lacks VirTues embedding')
            self.virtues,self.chids=load_virtues(self.fargs,device,[n for _,n in pairs])
            self.fargs.he_backbone=self.ckcfg.get('he_backbone','uni2h')
            self.fargs.hoptimus_checkpoint=self.ckcfg.get('he_encoder',{}).get('checkpoint',os.environ.get('HOPTIMUS0_CHECKPOINT'))
            from vipmae_final.features.he_encoders import load_he_encoder
            self.he_model,_=load_he_encoder(self.fargs,device)
            self.model=HistologyProteomicsModel(len(self.panel),256,6,8,he_feature_dim=1536,sp_feature_dim=512)
            self.model.load_state_dict(state,strict=True);self.support=[0,0,224,224]
        elif kind in ('gigatime','rosie'):
            wanted='gigatime' if kind=='gigatime' else 'rosie_pixel'
            if self.ckcfg.get('model')!=wanted:raise ValueError(f'Expected {wanted} task checkpoint; patch-vector ROSIE is not cell-resolved')
            self.slots=list(range(1,len(self.panel))) if self.ckcfg.get('mixed_mask') else self.vis
            expected=self.ckcfg.get('visible_markers')
            if not self.ckcfg.get('mixed_mask') and (expected is None or [canonical(x) for x in expected]!=[canonical(x) for x in self.visible]):
                raise ValueError('Single-condition baseline visible marker set/order must match training config')
            if kind=='gigatime':
                import train_baseline as b
                sys.path.insert(0,str(b.GIGA_ROOT/'scripts'));from archs import gigatime
                self.model=gigatime(num_classes=len(self.panel),input_channels=3+2*len(self.slots));self.support=[48,48,128,128]
            else:
                from torchvision.models import convnext_small
                self.model=convnext_small(weights=None);old=self.model.features[0][0]
                self.model.features[0][0]=nn.Conv2d(3+2*len(self.slots),old.out_channels,old.kernel_size,old.stride,old.padding,bias=old.bias is not None)
                self.model.classifier[2]=nn.Linear(self.model.classifier[2].in_features,len(self.panel));self.support=[0,0,224,224]
            self.model.load_state_dict(state,strict=True)
            q=load_json(Path(calibration_dir or self.model_dir)/'q999_train.json')
            if q['panel']!=self.panel:raise ValueError('Baseline q999 panel mismatch')
            self.q=np.asarray(q['q999'],np.float32)
        elif kind=='miphei':
            from miphei_adapter import build_miphei
            from miphei_virtues import VisibleSP
            if self.ckcfg.get('architecture_version')!='miphei_virtues_conditioned_v1':raise ValueError('Unsupported MIPHEI architecture')
            self.fargs=foundation_args(self.project)
            aligned=self.ckcfg.get('training_protocol')=='vipmae_aligned_miphei_loss_v1'
            self.aligned=aligned
            modes={'requested':self.vis}
            self.sp=VisibleSP(self.fargs,device,self.panel,modes,include_all_markers=aligned)
            if 'virtues_marker_indices' in self.ckcfg and self.sp.indices!=self.ckcfg['virtues_marker_indices']:
                # Legacy mixed-mask model used the union of four mode masks.
                self.sp=VisibleSP(self.fargs,device,self.panel,{'trained':self.ckcfg['virtues_marker_indices']})
            self.model=build_miphei(len(self.panel),hoptimus_checkpoint=self.ckcfg['hoptimus_checkpoint'],use_lora=False)
            info=self.model.load_state_dict(state,strict=False)
            expected_missing={k for k in self.model.state_dict() if k.startswith('encoder.')} if not any(k.startswith('encoder.') for k in state) else set()
            if set(info.missing_keys)!=expected_missing or info.unexpected_keys:raise ValueError('MIPHEI checkpoint keys mismatch')
            q=load_json(Path(calibration_dir or self.model_dir)/'q999_train.json')
            if q['panel']!=self.panel:raise ValueError('MIPHEI q999 mismatch')
            self.q=np.asarray(q['q999'],np.float32);self.support=[0,0,224,224] if aligned else [48,48,128,128]
        else:raise ValueError(f'Unknown adapter {kind}')
        self.model.to(device).eval().requires_grad_(False)
        del self.state,self.weights
        return self
    @torch.inference_mode()
    def predict(self,row,he,raw,capture=False):
        d=self.device;h=torch.from_numpy(he)[None].to(d)
        if self.kind=='vipmae':
            from vipmae_final.features.he_encoders import extract_he_features
            from vipmae_final.training.runner_base import online_sp_features_batch
            rr=reference_raw(self.cfg,row,raw);q=reference_q(self.cfg,row['sample']);scaled=np.clip(rr/q[:,None,None],0,1)*255
            visible=torch.zeros((1,len(self.panel)),dtype=torch.bool,device=d);visible[:,self.vis]=True
            if self.vis:
                # Exactly reproduce the saved BM inference's q convention; log it.
                vq=q[self.vi] if self.cfg['dataset']=='bone_marrow' else np.full(len(self.vi),255)
                sp=online_sp_features_batch(self.virtues,self.chids,torch.from_numpy(scaled[self.vi].astype(np.uint8))[None].to(d),visible[:,self.vi],torch.tensor(vq,dtype=torch.float32,device=d)[None],d)
            else:sp=torch.zeros((1,28,28,512),device=d)
            hf=extract_he_features(self.he_model,h,d,False)
            out=self.model(torch.cat([h,h.new_zeros((1,1,224,224))],1),channel_mask=~visible,he_features=hf,sp_features=sp,return_logits=True)
            native=out[0].float()
            values=((out.float()+.9)/1.8).clamp(0,1)
            scale=torch.tensor(q,device=d)[None,:,None,None]
        else:
            # Baseline raw cache is positional as in original training. Common
            # feature contract excludes channels whose identity varies by sample.
            if self.kind=='miphei':
                if self.panel==self.cfg['panel']:rr=reference_raw(self.cfg,row,raw)
                else:raise ValueError('MIPHEI requires an explicit output-to-cache panel map')
            else:rr=raw
            if len(rr)!=len(self.panel):raise ValueError('Raw channel count mismatch')
            target=torch.tensor(np.clip(rr/self.q[:,None,None],0,1),device=d)[None]
            mean=h.new_tensor([.485,.456,.406])[None,:,None,None];std=h.new_tensor([.229,.224,.225])[None,:,None,None]
            if self.kind=='gigatime':
                hh=resize(h[:,:,48:176,48:176],224);tt=resize(target[:,:,48:176,48:176],224)
                vals=tt[:,self.slots].clone();vm=vals.new_tensor([i in self.vis for i in self.slots])[None,:,None,None]
                inp=torch.cat([hh,vals*vm,vm.expand_as(vals)],1) if self.slots else hh
                logits=self.model(inp);native=logits[0].float()
                values=torch.sigmoid(logits).float()
            elif self.kind=='rosie':
                # Original stride-8 dense vector reconstruction, no invented decoder.
                hp=F.pad((h-mean)/std,(64,64,64,64));tp=F.pad(target,(64,64,64,64));centers=[(y,x) for y in range(0,224,8) for x in range(0,224,8)];out=[]
                for start in range(0,len(centers),self.window_batch):
                    cs=centers[start:start+self.window_batch];hh=resize(torch.cat([hp[:,:,y:y+128,x:x+128] for y,x in cs]),224)
                    if self.slots:
                        tt=resize(torch.cat([tp[:,self.slots,y:y+128,x:x+128] for y,x in cs]),224);vm=tt.new_tensor([i in self.vis for i in self.slots])[None,:,None,None]
                        hh=torch.cat([hh,tt*vm,vm.expand_as(tt)],1)
                    out.append(self.model(hh).float())
                native=torch.cat(out).float()
                values=resize(native.T.reshape(1,len(self.panel),28,28),224).clamp(0,1)
            else:
                if not self.aligned:
                    h=resize(h[:,:,48:176,48:176],224);target=resize(target[:,:,48:176,48:176],224)
                visible=torch.zeros((1,len(self.panel)),dtype=torch.bool,device=d);visible[:,self.vis]=True
                sp_input=(target*255).to(torch.uint8).float()/255 if self.aligned else target
                sp,vis=self.sp({'marker_input':sp_input*visible[:,:,None,None],'visible_mask_full':visible})
                # MIPHEI config has RGB std [58.395,57.12,57.375]/255.
                mstd=h.new_tensor([58.395,57.12,57.375])[None,:,None,None]/255
                logits=self.model((h-mean)/mstd,sp,vis);native=logits[0].float()
                values=((logits.float()+.9)/1.8).clamp(0,1)
            scale=torch.tensor(self.q,device=d)[None,:,None,None]
        if capture:
            if not torch.isfinite(native).all():raise ValueError('Nonfinite native output')
            self.last_prediction={
                'native_output':native.detach().cpu().numpy(),
                'normalized_sp':values[0].float().detach().cpu().numpy(),
                'q999':scale.flatten().float().cpu().numpy(),
                'panel':np.asarray(self.panel),
                'fov_in_cache':np.asarray(self.support,dtype=np.int64),
                'native_output_kind':np.asarray({'vipmae':'linear_IF_logits','gigatime':'pre_sigmoid_logits','rosie':'stride8_local_vectors_in_yx_order','miphei':'tanh_IF_output'}[self.kind])}
        raw_pred=(values*scale)[:,self.common_ids]
        if self.support[2]==128:raw_pred=resize(raw_pred,128)
        else:raw_pred=raw_pred[:,:,48:176,48:176]
        if not torch.isfinite(raw_pred).all():raise ValueError('Nonfinite prediction')
        return raw_pred[0].cpu().numpy()
