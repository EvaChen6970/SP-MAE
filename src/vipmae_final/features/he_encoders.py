"""Explicit frozen pathology encoder dispatch for controlled ViP-MAE ablations."""
from pathlib import Path
import json,torch
HOPTIMUS_MEAN=(0.707223,0.578729,0.703617)
HOPTIMUS_STD=(0.211883,0.230117,0.177517)

def load_he_encoder(args,device):
    name=getattr(args,'he_backbone','uni2h')
    if name=='uni2h':
        from .foundation_models import load_uni2h
        model,targets=load_uni2h(args,device)
        model._vipmae_he_metadata={'name':'uni2h','checkpoint':str(args.uni2h_checkpoint),'feature_dim':1536,'spatial_tokens':256,'prefix_tokens':9,'mean':[.485,.456,.406],'std':[.229,.224,.225],'frozen':not bool(args.lora_rank)}
        return model,targets
    if name!='hoptimus0':raise ValueError('Unknown HE backbone: '+name)
    if getattr(args,'lora_rank',0):raise ValueError('This H-Optimus ablation requires a fully frozen encoder')
    import timm
    path=Path(args.hoptimus_checkpoint)
    if not path.is_file():raise FileNotFoundError(path)
    print(json.dumps({'event':'load_he_encoder','name':name,'checkpoint':str(path)}),flush=True)
    model=timm.create_model('vit_giant_patch14_reg4_dinov2',img_size=224,drop_path_rate=0.,num_classes=0,global_pool='',pretrained=False,init_values=1e-5,dynamic_img_size=False)
    state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if isinstance(state,dict) and 'state_dict' in state:state=state['state_dict']
    model.load_state_dict(state,strict=True);del state
    model=model.to(device).eval().requires_grad_(False)
    if model.num_prefix_tokens!=5 or model.num_features!=1536:raise ValueError('Unexpected H-Optimus token layout')
    model._vipmae_he_metadata={'name':name,'checkpoint':str(path),'architecture':'vit_giant_patch14_reg4_dinov2','feature_dim':1536,'spatial_tokens':256,'prefix_tokens':5,'mean':list(HOPTIMUS_MEAN),'std':list(HOPTIMUS_STD),'frozen':True,'weights_loaded_strictly':True,'preprocessing_source':'bioptimus/H-optimus-0 official config.json'}
    print(json.dumps({'event':'he_encoder_loaded',**model._vipmae_he_metadata,'parameters':sum(p.numel() for p in model.parameters())}),flush=True)
    return model,[]

def extract_he_features(model,he,device,train_lora=False):
    meta=getattr(model,'_vipmae_he_metadata',{'name':'uni2h'})
    if meta['name']=='uni2h':
        from .foundation_models import extract_uni2h
        return extract_uni2h(model,he,device,train_lora)
    if train_lora:raise ValueError('H-Optimus is frozen in this ablation')
    if he.ndim!=4 or tuple(he.shape[1:])!=(3,224,224):raise ValueError('Expected Bx3x224x224 RGB input')
    mean=he.new_tensor(meta['mean'])[None,:,None,None];std=he.new_tensor(meta['std'])[None,:,None,None]
    x=(he.to(device)-mean.to(device))/std.to(device)
    with torch.no_grad(),torch.autocast(device_type='cuda',enabled=device.type=='cuda',dtype=torch.float16):
        tokens=model.forward_features(x)
        if tokens.ndim!=3 or tokens.shape[1:]!=(261,1536):raise ValueError('Expected H-Optimus CLS+4 registers+256 spatial tokens, got '+str(tuple(tokens.shape)))
        tokens=tokens[:,5:,:]
    return tokens.float()
