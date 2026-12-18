"""Select a trained component independently of the lambda-zero deployment fallback."""
import hashlib
from pathlib import Path

import torch

from geobaseline.io import file_sha256,load_json,save_csv
from geobaseline.runtime import seed_everything
from .durable_json import atomic_json
from .foundation_train import CountryHead,classifier_loss
from .lt_soups_math import atomic_checkpoint
from .streetclip_lora_rerank import CONFIG
from .streetclip_rerank import WEIGHTS,local_scores,rank_report,rerank

POSITIVE_WEIGHTS=tuple(w for w in WEIGHTS if w>0)


def model_sha(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        value=value.detach().cpu().contiguous()
        digest.update(name.encode());digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode());digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def verify_trained_checkpoint(directory):
    directory=Path(directory);meta=load_json(directory/'training_complete.json')
    if file_sha256(directory/'best.pt')!=meta['checkpoint_sha256']:
        raise ValueError('Trained CLAHE checkpoint bytes changed')
    state=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    if state.get('spec')!=meta.get('spec'):
        raise ValueError('Trained CLAHE metadata and checkpoint recipes differ')
    if (state.get('epoch',0)<1 or state.get('training_steps',0)<1
            or meta.get('epoch')!=state['epoch'] or meta.get('head_training_steps')!=state['training_steps']):
        raise ValueError('CLAHE component must have completed training; epoch zero is forbidden')
    actual=model_sha(state['model'])
    if actual!=state.get('trained_model_sha256') or actual==state.get('initial_model_sha256'):
        raise ValueError('CLAHE component is unchanged initialization or has invalid provenance')
    return {'head_epoch':state['epoch'],'training_steps':state['training_steps'],'seed':state['spec']['seed'],
            'checkpoint_sha256':meta['checkpoint_sha256'],'trained_model_sha256':actual}


def load_trained_head(directory,device):
    info=verify_trained_checkpoint(directory)
    state=torch.load(Path(directory)/'best.pt',map_location='cpu',weights_only=True)
    weights=state['model']['linear.weight']
    head=CountryHead(weights.shape[1],weights.shape[0],scale=state['scale']).to(device)
    head.load_state_dict(state['model'])
    return head.eval().requires_grad_(False)


@torch.no_grad()
def positive_rank(base,scores,y,labels,support):
    options=[]
    for weight in POSITIVE_WEIGHTS:
        ids,_=rerank(base,scores,weight)
        metric=rank_report(ids,y,labels,support)[0]
        options.append((metric['macro_f1_supported'],metric['top1_accuracy'],-weight))
    return max(options)


def fit_reranker(directory,seed,train,validation,labels,support,device,provenance,config=None):
    """Same head/loss/schedule as v1; component candidates are epochs 1..E only."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    config=dict(CONFIG if config is None else config)
    if config['epochs']<1:raise ValueError('A CLAHE component requires at least one trained epoch')
    spec={'seed':seed,'config':config,'weights':list(WEIGHTS),'provenance':provenance,
          'component_selection':'Best validation MF1/Top1/lowest positive lambda/earliest trained epoch; no epoch0',
          'deployment_selection':'Compare trained component against lambda0 baseline; keep trained component even if lambda0 wins'}
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:
        raise ValueError('CLAHE trained-head recipe changed')
    atomic_json(directory/'spec.json',spec)
    if (directory/'training_complete.json').exists():
        value=load_json(directory/'training_complete.json')
        if value['spec']!=spec:raise ValueError('Completed trained head belongs to another recipe')
        verify_trained_checkpoint(directory);return value
    x,y,base=train;vx,vy,vbase=validation
    seed_everything(seed,True)
    head=CountryHead(x.shape[-1],len(labels)).to(device)
    initial_sha=model_sha(head.state_dict())
    optimizer=torch.optim.AdamW(head.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=config['eta_min'])
    counts=torch.tensor([int(r['train']) for r in support],device=device)
    baseline=rank_report(vbase.topk(5,1).indices,vy,labels,support)[0]
    best=None;selected=None;steps=0;history=[]
    for epoch in range(1,config['epochs']+1):
        seed_everything(seed+epoch,True);head.train()
        for ids in torch.randperm(len(y),device=device).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            scores=base[ids]+config['train_weight']*local_scores(head,x[ids],config['method'])
            loss=classifier_loss(scores,y[ids],'logit_adjusted',counts,config['tau'])
            if not torch.isfinite(loss):raise ValueError('Non-finite trained CLAHE head loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5.);optimizer.step();steps+=1
        scheduler.step();head.eval()
        with torch.no_grad():rank=positive_rank(vbase,local_scores(head,vx,config['method']),vy,labels,support)
        key=(*rank,-epoch)
        entry={'epoch':epoch,'positive_weight':-rank[2],'positive_val_macro_f1':rank[0],
               'positive_val_top1':rank[1],'training_steps':steps}
        history.append(entry)
        if best is None or key>best:
            best=key;selected=dict(entry)
            atomic_checkpoint(directory/'best.pt',{'model':head.state_dict(),'spec':spec,'epoch':epoch,
                'training_steps':steps,'selection':entry,'scale':head.scale,
                'initial_model_sha256':initial_sha,'trained_model_sha256':model_sha(head.state_dict())})
        # Keep the actual last trained state for audit/recovery, never as a baseline placeholder.
        atomic_checkpoint(directory/'last.pt',{'model':head.state_dict(),'spec':spec,'epoch':epoch,
            'training_steps':steps,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'history':history,'scale':head.scale,'initial_model_sha256':initial_sha})
        save_csv(directory/'validation_history.csv',history,list(history[0]))
        if epoch==1 or epoch%10==0:print({'stage':'trained_clahe_head','seed':seed,**entry},flush=True)
    better=(selected['positive_val_macro_f1'],selected['positive_val_top1'],-selected['positive_weight'])>(baseline['macro_f1_supported'],baseline['top1_accuracy'],0.)
    result={'spec':spec,'epoch':selected['epoch'],'head_training_steps':selected['training_steps'],
            'weight':selected['positive_weight'] if better else 0.,'best_positive_weight':selected['positive_weight'],
            'positive_val_macro_f1':selected['positive_val_macro_f1'],'positive_val_top1':selected['positive_val_top1'],
            'val_macro_f1':selected['positive_val_macro_f1'] if better else baseline['macro_f1_supported'],
            'val_top1':selected['positive_val_top1'] if better else baseline['top1_accuracy'],
            'baseline_fallback':not better,'component_is_trained':True,'baseline_fallback_replaces_component':False,
            'checkpoint_sha256':file_sha256(directory/'best.pt')}
    atomic_json(directory/'training_complete.json',result)
    verify_trained_checkpoint(directory)
    return result
