"""Supervised GeoGuessr LoRA stage used in the verified reproduction."""
import json
import time
import torch
from torch.utils.data import DataLoader
from geobaseline.io import file_sha256, load_json, save_csv
from geobaseline.runtime import seed_everything
from geobaseline.train import save_checkpoint
from .foundation_cache import RawImages, collate_images
from .foundation_train import classifier_loss, evaluate_head
from .residual_cache import atomic_json
from .streetclip_adapt import adapted_state, restore_adapters, encode_train
MixedImages = RawImages
GLOBAL = {'epochs':6,'patience':7,'micro_batch':8,'effective_batch':32,
          'workers':4,'lr_head':1e-4,'lr_lora':1e-4,'tau':.5,'checkpoint_steps':100}


@torch.inference_mode()
def global_features(model,processor,root,rows,device,batch=8,workers=4,*,encode_fn=None):
    encode_batch=encode_train if encode_fn is None else encode_fn
    loader=DataLoader(MixedImages(root,rows),batch_size=batch,shuffle=False,num_workers=workers,collate_fn=collate_images)
    values=[encode_batch(images,model,processor,device,(672,294)) for images,_ in loader]
    return torch.cat(values)


def train_global(directory,seed,model,head,processor,root,rows,labels,support,device,spec,config=None,*,encode_fn=None):
    encode_batch=encode_train if encode_fn is None else encode_fn
    config=dict(GLOBAL if config is None else config)
    if config['effective_batch']%config['micro_batch']:
        raise ValueError('Effective batch must be divisible by micro batch')
    spec=dict(spec,seed=seed,config=config)
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:raise ValueError('Fine-tune resume plan changed')
    atomic_json(directory/'spec.json',spec)
    if (directory/'training_complete.json').exists():
        done=load_json(directory/'training_complete.json')
        if done['checkpoint_sha256']!=file_sha256(directory/'best.pt'):raise ValueError('Fine-tuned checkpoint changed')
        return done
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    y=torch.tensor([int(r['label_id']) for r in train],device=device)
    vy=torch.tensor([int(r['label_id']) for r in val],device=device)
    counts=torch.bincount(y,minlength=len(labels))
    if bool((counts<=0).any()):
        floor=config.get('prior_count_floor',0)
        if floor<=0:raise ValueError('Every output label requires train support or an explicit prior-count floor')
        counts=counts.clamp_min(floor)
    adapters=[p for p in model.parameters() if p.requires_grad]
    if not adapters:raise ValueError('No trainable LoRA parameters')
    optimizer=torch.optim.AdamW([{'params':head.parameters(),'lr':config['lr_head'],'weight_decay':1e-4},
                                {'params':adapters,'lr':config['lr_lora'],'weight_decay':0.}])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    epoch,offset,best,bad,history,loss_sum=1,0,-1.,0,[],0.

    def weights():
        return {'head':head.state_dict(),'adapters':adapted_state(model),'spec':spec,
                'epoch':epoch,'offset':offset,'best_score':best,'bad_epochs':bad,'history':history,'loss_sum':loss_sum}

    def last():
        return dict(weights(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict())

    if (directory/'last.pt').exists():
        state=torch.load(directory/'last.pt',map_location=device,weights_only=True)
        if state['spec']!=spec:raise ValueError('Fine-tune checkpoint belongs to another plan')
        head.load_state_dict(state['head']);restore_adapters(model,state['adapters'])
        optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        epoch,offset,best,bad,history,loss_sum=(state[k] for k in ('epoch','offset','best_score','bad_epochs','history','loss_sum'))
    else:
        vx=global_features(model,processor,root,val,device,config['micro_batch'],config['workers'],encode_fn=encode_batch)
        m=evaluate_head(head,vx,vy,labels,support)[0];best=m['macro_f1_supported'];del vx
        save_checkpoint(directory/'best.pt',dict(weights(),selected_epoch=0,validation=m))
        atomic_json(directory/'initial_validation.json',m)
        save_checkpoint(directory/'last.pt',last())
    while epoch<=config['epochs'] and bad<config['patience']:
        seed_everything(seed+epoch,True)
        order=torch.randperm(len(train)).tolist()
        if offset and offset%config['effective_batch'] and offset!=len(train):raise ValueError('Checkpoint is not at an optimizer boundary')
        batches=[order[i:i+config['micro_batch']] for i in range(offset,len(train),config['micro_batch'])]
        loader=DataLoader(MixedImages(root,train),batch_sampler=batches,num_workers=config['workers'],collate_fn=collate_images)
        model.eval();head.train();optimizer.zero_grad(set_to_none=True)
        began=time.monotonic();steps=offset//config['effective_batch']
        for images,indices in loader:
            ids=torch.tensor(indices,device=device)
            features=encode_batch(images,model,processor,device,(672,294))
            loss=classifier_loss(head(features),y[ids],'logit_adjusted',counts,config['tau'])
            if not torch.isfinite(loss):raise ValueError('Non-finite StreetCLIP loss')
            block=offset//config['effective_batch']*config['effective_batch']
            denominator=min(config['effective_batch'],len(train)-block)
            scaler.scale(loss*len(ids)/denominator).backward()
            offset+=len(ids);loss_sum+=float(loss.detach())*len(ids)
            if offset==block+denominator:
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_([*adapters,*head.parameters()],5.)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);steps+=1
                if steps%config['checkpoint_steps']==0:
                    save_checkpoint(directory/'last.pt',last())
                    print(json.dumps({'stage':'lora_train','seed':seed,'epoch':epoch,'images':offset,'total':len(train)}),flush=True)
        vx=global_features(model,processor,root,val,device,config['micro_batch'],config['workers'],encode_fn=encode_batch)
        metric=evaluate_head(head,vx,vy,labels,support)[0];del vx
        score=metric['macro_f1_supported'];improved=score>best
        best=max(best,score);bad=0 if improved else bad+1
        history.append({'epoch':epoch,'train_loss':loss_sum/len(train),'val_macro_f1':score,
                        'val_top1':metric['top1_accuracy'],'bad_epochs':bad,'seconds':time.monotonic()-began})
        if improved:save_checkpoint(directory/'best.pt',dict(weights(),selected_epoch=epoch,validation=metric))
        scheduler.step();epoch+=1;offset=0;loss_sum=0.
        save_checkpoint(directory/'last.pt',last())
        save_csv(directory/'history.csv',history,list(history[0]))
        print(json.dumps({'stage':'lora_epoch','seed':seed,**history[-1]}),flush=True)
    chosen=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    result={'spec':spec,'selected_epoch':chosen['selected_epoch'],'val_macro_f1':chosen['validation']['macro_f1_supported'],
            'checkpoint_sha256':file_sha256(directory/'best.pt')}
    atomic_json(directory/'training_complete.json',result)
    return result
