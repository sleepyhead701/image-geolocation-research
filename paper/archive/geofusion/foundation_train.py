"""124-way frozen-feature probes with isolated long-tail objectives."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from geobaseline.data import class_weights
from geobaseline.evaluation import export_report
from geobaseline.io import file_sha256,save_csv
from geobaseline.metrics import summarize
from geobaseline.runtime import seed_everything
from geobaseline.train import save_checkpoint
from .foundation_backbones import FOUNDATION_VERSION,MODELS
from .residual_cache import atomic_json

HEADS=[{'name':'linear_ce','kind':'linear','loss':'ce','tau':0.},
       {'name':'cosine_ce','kind':'cosine','loss':'ce','tau':0.},
       {'name':'cosine_weighted','kind':'cosine','loss':'weighted','tau':0.},
       {'name':'cosine_la_tau05','kind':'cosine','loss':'logit_adjusted','tau':.5},
       {'name':'cosine_la_tau1','kind':'cosine','loss':'logit_adjusted','tau':1.}]


class CountryHead(nn.Module):
    def __init__(self,dimension,classes,kind='cosine',scale=25.):
        super().__init__()
        if kind not in ('linear','cosine'):raise ValueError('Unknown classifier')
        self.kind,self.scale=kind,scale
        self.linear=nn.Linear(dimension,classes,bias=kind=='linear')

    def forward(self,x):
        if self.kind=='linear':return self.linear(x)
        return self.scale*F.linear(F.normalize(x,dim=1),F.normalize(self.linear.weight,dim=1))


def classifier_loss(logits,targets,method,counts,tau=1.):
    if method=='ce':return F.cross_entropy(logits,targets)
    if method=='weighted':
        weights=class_weights(counts).to(logits.device)
        return (F.cross_entropy(logits,targets,reduction='none')*weights[targets]).mean()
    if method=='logit_adjusted':
        counts=torch.as_tensor(counts,device=logits.device,dtype=logits.dtype)
        if bool((counts<=0).any()):raise ValueError('Every class requires train support')
        log_prior=(counts/counts.sum()).log()
        # Training adjustment only. Evaluate raw logits: do not subtract the
        # prior again and do not combine this with sample weighting.
        return F.cross_entropy(logits+tau*log_prior,targets)
    raise ValueError('Unknown objective '+method)


def draw_train_indices(targets, counts, policy):
    if policy == 'shuffle':
        return torch.randperm(len(targets), device=targets.device)
    if policy == 'natural_replacement':
        return torch.randint(len(targets), (len(targets),), device=targets.device)
    if policy == 'class_uniform_replacement':
        inverse_counts = torch.as_tensor(counts, dtype=torch.float32, device=targets.device).reciprocal()
        return torch.multinomial(inverse_counts[targets], len(targets), replacement=True)
    raise ValueError(f'Unknown sampling policy: {policy}')


def source_fingerprint():
    root=Path(__file__).resolve().parents[1]
    names=['geofusion/foundation_backbones.py','geofusion/foundation_cache.py',
           'geofusion/foundation_train.py','geofusion/foundation_suite.py','geofusion/foundation_predict.py',
           'geobaseline/data.py','geobaseline/io.py','geobaseline/metrics.py','geobaseline/preprocessing.py']
    return {name:file_sha256(root/name) for name in names}


def split_tensors(cache,rows,device,split):
    directory=Path(cache)
    mapping={p:i for i,p in enumerate(json.loads((directory/'paths.json').read_text()))}
    features=np.load(directory/'features.npy',mmap_mode='r')
    records=[r for r in rows if r['split']==split]
    indices=[mapping[r['relative_path']] for r in records]
    x=torch.from_numpy(features[indices].copy()).to(device)
    y=torch.tensor([int(r['label_id']) for r in records],device=device)
    return x,y,records


@torch.inference_mode()
def evaluate_head(model,x,y,labels,support,collect=False):
    model.eval()
    k=len(labels);device=x.device
    cm=torch.zeros(k,k,dtype=torch.int64,device=device)
    c3=torch.zeros(k,dtype=torch.int64,device=device)
    c5=torch.zeros_like(c3);nll=0.;predictions=[]
    for start in range(0,len(y),2048):
        targets=y[start:start+2048]
        logits=model(x[start:start+2048]).float()
        nll+=F.cross_entropy(logits,targets,reduction='sum').item()
        top=logits.topk(min(5,k),dim=1).indices
        cm+=torch.bincount(targets*k+top[:,0],minlength=k*k).reshape(k,k)
        c3+=torch.bincount(targets[(top[:,:min(3,k)]==targets[:,None]).any(1)],minlength=k)
        c5+=torch.bincount(targets[(top==targets[:,None]).any(1)],minlength=k)
        if collect:
            probs=logits.softmax(1).gather(1,top).cpu().tolist()
            for i,(t,ids,scores) in enumerate(zip(targets.tolist(),top.tolist(),probs)):
                predictions.append({'index':start+i,'label_id':t,'top_ids':ids,'top_scores':scores})
    matrix=cm.cpu().numpy()
    metrics,per_class=summarize(matrix,c3.cpu().numpy(),c5.cpu().numpy(),nll,labels,support)
    metrics['expected_split_samples']=len(y)
    assert metrics['samples']==len(y)
    if collect:assert len(predictions)==len(y)
    return metrics,per_class,matrix,predictions


def train_head(*,encoder,head,seed,config,cache,cache_meta,labels,rows,support,summary,output,device,smoke=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    spec={'version':FOUNDATION_VERSION,'encoder':encoder,'model_spec':MODELS[encoder],
          'head':head,'seed':seed,'config':config,'cache_fingerprint':cache_meta['fingerprint'],
          'manifest_sha256':summary['manifest_sha256'],'labels':labels,
          'source_sha256':source_fingerprint(),'smoke_run':smoke}
    prior=output/'experiment.json'
    if prior.exists() and json.loads(prior.read_text())!=spec:raise ValueError('Head run provenance changed')
    if not prior.exists() and any(output.iterdir()):raise ValueError('Refusing to overwrite existing results')
    atomic_json(prior,spec)
    complete=output/'training_complete.json'
    if complete.exists():
        result=json.loads(complete.read_text())
        if file_sha256(output/'best.pt')!=result['checkpoint_sha256']:raise ValueError('Best weights changed')
        return result
    seed_everything(seed,config['deterministic'])
    x,y,_=split_tensors(cache,rows,device,'train')
    vx,vy,val_rows=split_tensors(cache,rows,device,'val')
    model=CountryHead(x.shape[1],len(labels),head['kind'],config['cosine_scale']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr_linear'] if head['kind']=='linear' else config['lr_cosine'],
                                 weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-5)
    counts=[int(r['train']) for r in support]
    history=[];best=-1.;bad=0;start=0
    candidates=[torch.load(p,map_location='cpu',weights_only=True) for p in [output/'last.pt',output/'best.pt'] if p.exists()]
    if any(c['spec']!=spec for c in candidates):raise ValueError('Resume config/source differs')
    if candidates:
        state=max(candidates,key=lambda c:c['epoch'])
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        start,best,bad,history=state['epoch']+1,state['best_score'],state['bad_epochs'],state['history']
    del candidates
    for epoch in range(start,config['epochs']):
        if bad>=config['patience']:break
        seed_everything(seed+epoch,config['deterministic'])
        model.train();began=time.monotonic();total=0.
        order=draw_train_indices(y,counts,config.get('train_sampling','shuffle'))
        for indices in order.split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x[indices])
            loss=classifier_loss(logits,y[indices],head['loss'],counts,head['tau'])
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite classifier loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step();total+=float(loss.item())*len(indices)
        metrics,_,_,_=evaluate_head(model,vx,vy,labels,support)
        improved=metrics['macro_f1_supported']>best
        best,bad=(metrics['macro_f1_supported'],0) if improved else (best,bad+1)
        entry={'epoch':epoch+1,'train_loss':total/len(y),'val_macro_f1':metrics['macro_f1_supported'],
               'val_top1':metrics['top1_accuracy'],'val_nll':metrics['unweighted_nll'],
               'lr':optimizer.param_groups[0]['lr'],'bad_epochs':bad,'seconds':time.monotonic()-began}
        scheduler.step();history.append(entry)
        state={'foundation_version':FOUNDATION_VERSION,'spec':spec,'model':model.state_dict(),
               'dimension':x.shape[1],'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
               'epoch':epoch,'best_score':best,'bad_epochs':bad,'history':history}
        if improved:save_checkpoint(output/'best.pt',state)
        save_checkpoint(output/'last.pt',state)
        atomic_json(output/'history.json',history);save_csv(output/'history.csv',history,list(entry))
        print(json.dumps({'stage':'head_epoch','encoder':encoder,'head':head['name'],'seed':seed,**entry}),flush=True)
    chosen=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(chosen['model'])
    metrics,pc,cm,pred=evaluate_head(model,vx,vy,labels,support,True)
    metrics.update({'split':'val','encoder':encoder,'head':head['name'],'seed':seed,
        'checkpoint_epoch':chosen['epoch']+1,'checkpoint_sha256':file_sha256(output/'best.pt'),
        'smoke_run':smoke,'partial_evaluation':smoke,'manifest_sha256':summary['manifest_sha256']})
    export_report(output/'validation',metrics,pc,cm,pred,val_rows,labels,plots=False)
    atomic_json(complete,metrics)
    del model,x,y,vx,vy,optimizer
    if device.type=='cuda':torch.cuda.empty_cache()
    return metrics


def test_head(*,directory,cache,labels,rows,support,device,smoke=False):
    directory=Path(directory);checkpoint=directory/'best.pt';digest=file_sha256(checkpoint)
    marker=directory/'complete.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if old['checkpoint_sha256']!=digest:raise ValueError('Test checkpoint changed')
        return old
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    spec=state['spec'];config=spec['config']
    model=CountryHead(state['dimension'],len(labels),spec['head']['kind'],config['cosine_scale']).to(device)
    model.load_state_dict(state['model'])
    x,y,records=split_tensors(cache,rows,device,'test')
    metrics,pc,cm,pred=evaluate_head(model,x,y,labels,support,True)
    metrics.update({'split':'test','encoder':spec['encoder'],'head':spec['head']['name'],'seed':spec['seed'],
       'checkpoint_epoch':state['epoch']+1,'checkpoint_sha256':digest,'smoke_run':smoke,
       'partial_evaluation':smoke,'manifest_sha256':spec['manifest_sha256']})
    export_report(directory/'test',metrics,pc,cm,pred,records,labels,plots=False)
    atomic_json(marker,metrics)
    del model,x,y,state
    if device.type=='cuda':torch.cuda.empty_cache()
    return metrics
