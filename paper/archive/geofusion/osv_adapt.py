"""Warm-start LoRA672 on spatially split OSV train, with original-train replay."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

from geobaseline.io import file_sha256,load_json,load_prepared,read_csv,save_csv
from geobaseline.runtime import seed_everything
from geobaseline.train import save_checkpoint
from .cache import canonical_hash
from .external_evaluate import load_journal
from .external_geometry import prepared_image
from .foundation_backbones import download_model,load_encoder
from .foundation_cache import RawImages,collate_images
from .foundation_train import CountryHead,classifier_loss,evaluate_head
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora,restore_adapters,adapted_state,encode_train
from .streetclip_extensions import SEEDS,summarize_results
from .streetclip_lora_rerank import encoder_preflight
from .streetclip_lora_xai import relocate
from .streetclip_linear_la_rerank import separate_output
from .streetclip_rerank import local_scores,rerank,evaluate,select_weight
from .streetclip_views import encode_e2_tiles
from .streetclip_xai_rerank import load_heads,verify_sources


GLOBAL={'epochs':4,'patience':2,'micro_batch':8,'effective_batch':64,'workers':4,
        'lr_head':1e-4,'lr_lora':1e-5,'tau':.5,'checkpoint_steps':100}
LOCAL={'epochs':40,'batch_size':512,'lr':5e-4,'tau':.5,'train_weight':.5}


class MixedImages(RawImages):
    def __getitem__(self,index):
        image,idx=super().__getitem__(index)
        if self.rows[index]['relative_path'].startswith(('osv_train/','osv_test/')):
            image=prepared_image(image,ui_masks=False)
        return image,idx


def bridge(directory,targets,root):
    directory.mkdir(parents=True,exist_ok=True)
    for name,target in targets.items():
        target=target.resolve();path=directory/name
        if not target.is_relative_to(root.resolve()):raise ValueError('Data link leaves authorized workspace')
        if path.exists() or path.is_symlink():
            if path.resolve()!=target:raise ValueError('Dataset bridge target changed')
        else:path.symlink_to(target,target_is_directory=True)


def joint_rows(osv,old):
    result=[dict(r,relative_path='osv_train/'+r['relative_path']) for r in osv]
    result += [dict(r,relative_path='old/'+r['relative_path'],domain='old') for r in old if r['split']=='train']
    if any(r['split'] not in ('train','val') for r in result):raise ValueError('Test data entered adaptation')
    return result


@torch.inference_mode()
def global_features(model,processor,root,rows,device,batch=8,workers=4,*,encode_fn=None):
    encode_batch=encode_train if encode_fn is None else encode_fn
    loader=DataLoader(MixedImages(root,rows),batch_size=batch,shuffle=False,num_workers=workers,collate_fn=collate_images)
    values=[encode_batch(images,model,processor,device,(672,294)) for images,_ in loader]
    return torch.cat(values)


def train_global(directory,seed,model,head,processor,root,rows,labels,support,device,spec,config=None,*,encode_fn=None,consistency=None,cue_supervision=None):
    encode_batch=encode_train if encode_fn is None else encode_fn
    config=dict(GLOBAL if config is None else config)
    if config['effective_batch']%config['micro_batch']:
        raise ValueError('Effective batch must be divisible by micro batch')
    spec=dict(spec,seed=seed,config=config)
    if consistency is not None:
        from .image_consistency import perturb,symmetric_kl,ramp_weight
        spec['consistency_regularization']=consistency
    if cue_supervision is not None:
        spec['geographic_cue_supervision']=cue_supervision.specification()
    cue_active=cue_supervision is not None and cue_supervision.weight>0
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
    groups=[{'params':head.parameters(),'lr':config['lr_head'],'weight_decay':1e-4},
            {'params':adapters,'lr':config['lr_lora'],'weight_decay':0.}]
    if cue_active:
        cue_supervision.to(device)
        groups.append({'params':cue_supervision.parameters(),'lr':config['lr_head'],'weight_decay':1e-4})
    clipped_parameters=[*adapters,*head.parameters()]
    if cue_active:clipped_parameters.extend(cue_supervision.parameters())
    optimizer=torch.optim.AdamW(groups)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    epoch,offset,best,bad,history,loss_sum=1,0,-1.,0,[],0.

    def weights():
        result={'head':head.state_dict(),'adapters':adapted_state(model),'spec':spec,
                'epoch':epoch,'offset':offset,'best_score':best,'bad_epochs':bad,'history':history,'loss_sum':loss_sum}
        if cue_active:result['cue_head']=cue_supervision.state_dict()
        return result

    def last():
        return dict(weights(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict())

    if (directory/'last.pt').exists():
        state=torch.load(directory/'last.pt',map_location=device,weights_only=True)
        if state['spec']!=spec:raise ValueError('Fine-tune checkpoint belongs to another plan')
        head.load_state_dict(state['head']);restore_adapters(model,state['adapters'])
        if cue_active:cue_supervision.load_state_dict(state['cue_head'])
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
        if cue_active:cue_supervision.train()
        began=time.monotonic();steps=offset//config['effective_batch']
        for images,indices in loader:
            ids=torch.tensor(indices,device=device)
            features=encode_batch(images,model,processor,device,(672,294))
            logits=head(features)
            loss=classifier_loss(logits,y[ids],'logit_adjusted',counts,config['tau'])
            if cue_active:
                cue_loss=cue_supervision.loss(features,ids)
                loss=loss+cue_supervision.weight*cue_loss
            if consistency is not None and consistency['weight']>0:
                perturbed=[perturb(image,train[i]['relative_path'],seed,epoch,consistency)
                           for image,i in zip(images,indices)]
                other=head(encode_batch(perturbed,model,processor,device,(672,294)))
                agreement=symmetric_kl(logits,other,consistency['temperature'])
                loss=loss+ramp_weight(consistency,epoch,offset+len(indices),len(train))*agreement
            if not torch.isfinite(loss):raise ValueError('Non-finite OSV adaptation loss')
            block=offset//config['effective_batch']*config['effective_batch']
            denominator=min(config['effective_batch'],len(train)-block)
            scaler.scale(loss*len(ids)/denominator).backward()
            offset+=len(ids);loss_sum+=float(loss.detach())*len(ids)
            if offset==block+denominator:
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(clipped_parameters,5.)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);steps+=1
                if steps%config['checkpoint_steps']==0:
                    save_checkpoint(directory/'last.pt',last())
                    progress={'stage':'osv_lora_train','seed':seed,'epoch':epoch,'images':offset,'total':len(train)}
                    if consistency is not None and consistency['weight']>0:
                        progress.update(last_batch_consistency_kl=float(agreement.detach()),
                                        consistency_weight=ramp_weight(consistency,epoch,offset,len(train)))
                    if cue_active:
                        progress.update(last_batch_cue_loss=float(cue_loss.detach()),cue_weight=cue_supervision.weight)
                    print(json.dumps(progress),flush=True)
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
        print(json.dumps({'stage':'osv_lora_epoch','seed':seed,**history[-1]}),flush=True)
    chosen=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    result={'spec':spec,'selected_epoch':chosen['selected_epoch'],'val_macro_f1':chosen['validation']['macro_f1_supported'],
            'checkpoint_sha256':file_sha256(directory/'best.pt')}
    atomic_json(directory/'training_complete.json',result)
    return result


@torch.inference_mode()
def build_feature_cache(directory,root,rows,model,head,processor,device,spec,*,encode_fn=None,crop_fn=None,batch_size=8,workers=4):
    encode_batch=encode_train if encode_fn is None else encode_fn
    crop_batch=encode_e2_tiles if crop_fn is None else crop_fn
    directory.mkdir(parents=True,exist_ok=True)
    fingerprint=canonical_hash(spec)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:raise ValueError('Adapted crop cache plan changed')
    atomic_json(directory/'spec.json',spec)
    marker=directory/'complete.json'
    if marker.exists():
        m=load_json(marker)
        if m['fingerprint']!=fingerprint or any(file_sha256(directory/n)!=s for n,s in m['sha256'].items()):raise ValueError('Adapted crop cache changed')
        return m
    progress=load_json(directory/'progress.json') if (directory/'progress.json').exists() else {'completed':0,'fingerprint':fingerprint}
    if progress['fingerprint']!=fingerprint:raise ValueError('Adapted cache resume fingerprint changed')
    done=progress['completed'];arrays={}
    if not 0<=done<=len(rows):raise ValueError('Invalid adapted cache progress')
    for key in ('global','crops'):
        if (directory/(key+'.npy')).exists():arrays[key]=np.load(directory/(key+'.npy'),mmap_mode='r+')
    if done and len(arrays)!=2:raise ValueError('Committed adapted cache is missing arrays')
    loader=DataLoader(Subset(MixedImages(root,rows),range(done,len(rows))),batch_size=batch_size,
                      shuffle=False,num_workers=workers,collate_fn=collate_images)
    for step,(images,indices) in enumerate(loader):
        if indices!=list(range(done,done+len(images))):raise ValueError('Adapted cache order changed')
        values={'global':encode_batch(images,model,processor,device,(672,294)).cpu().numpy(),
                'crops':crop_batch(images,model,processor,device).cpu().numpy()}
        if values['crops'].shape!=(len(images),4,values['global'].shape[-1]):
            raise ValueError('Unexpected adapted crop feature shape')
        for key,value in values.items():
            if not np.isfinite(value).all():raise ValueError('Invalid adapted features')
            if key not in arrays:arrays[key]=np.lib.format.open_memmap(directory/(key+'.npy'),mode='w+',dtype='float32',shape=(len(rows),*value.shape[1:]))
            if arrays[key].shape!=(len(rows),*value.shape[1:]):raise ValueError('Adapted cache array shape changed')
            arrays[key][done:done+len(images)]=value;arrays[key].flush()
        done+=len(images);atomic_json(directory/'progress.json',{'completed':done,'fingerprint':fingerprint})
        if step==0 or (step+1)%100==0 or done==len(rows):print(json.dumps({'stage':'adapted_global_crop_cache','completed':done,'total':len(rows)}),flush=True)
    if done!=len(rows) or len(arrays)!=2:raise ValueError('Adapted feature extraction incomplete')
    atomic_json(directory/'paths.json',[r['relative_path'] for r in rows])
    result={'fingerprint':fingerprint,'images':done,'dimension':arrays['global'].shape[-1],
            'sha256':{n:file_sha256(directory/n) for n in ('global.npy','crops.npy','paths.json')}}
    atomic_json(marker,result);return result


def split_features(cache,rows,split,device):
    ids=[i for i,r in enumerate(rows) if r['split']==split]
    records=[rows[i] for i in ids]
    gx=torch.from_numpy(np.load(cache/'global.npy',mmap_mode='r')[ids].copy()).to(device)
    cx=torch.from_numpy(np.load(cache/'crops.npy',mmap_mode='r')[ids].copy()).to(device)
    y=torch.tensor([int(r['label_id']) for r in records],device=device)
    return gx,cx,y,records


def train_local(directory,seed,head,initial_local,train,val,labels,support,counts,device,spec,config=None):
    config=dict(LOCAL if config is None else config);spec=dict(spec,config=config,seed=seed)
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:raise ValueError('Rerank adaptation plan changed')
    atomic_json(directory/'spec.json',spec)
    if (directory/'training_complete.json').exists():
        result=load_json(directory/'training_complete.json')
        if file_sha256(directory/'best.pt')!=result['checkpoint_sha256']:raise ValueError('Adapted reranker changed')
        return result
    local=CountryHead(train[0].shape[-1],len(labels)).to(device)
    local.load_state_dict(initial_local.state_dict())
    optimizer=torch.optim.AdamW(local.parameters(),lr=config['lr'],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-5)
    x,y,base=train;vx,vy,vbase=val
    if (directory/'last.pt').exists():
        last=torch.load(directory/'last.pt',map_location=device,weights_only=True)
        if last['spec']!=spec:raise ValueError('Local resume checkpoint plan changed')
        local.load_state_dict(last['model']);optimizer.load_state_dict(last['optimizer']);scheduler.load_state_dict(last['scheduler'])
        start,best,history=last['epoch']+1,tuple(last['rank']),last['history']
    else:
        local.eval()
        with torch.no_grad():rank=select_weight(vbase,local_scores(local,vx,'classwise'),vy,labels,support)
        best=(*rank,0);history=[{'epoch':0,'weight':-rank[2],'val_macro_f1':rank[0],'val_top1':rank[1]}];start=1
        save_checkpoint(directory/'best.pt',{'model':local.state_dict(),'spec':spec,'selection':history[0]})
    for epoch in range(start,config['epochs']+1):
        seed_everything(seed+epoch,True);local.train()
        for ids in torch.randperm(len(y),device=device).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            score=base[ids]+config['train_weight']*local_scores(local,x[ids],'classwise')
            loss=classifier_loss(score,y[ids],'logit_adjusted',counts,config['tau'])
            if not torch.isfinite(loss):raise ValueError('Non-finite adapted rerank loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(local.parameters(),5.);optimizer.step()
        scheduler.step();local.eval()
        with torch.no_grad():rank=select_weight(vbase,local_scores(local,vx,'classwise'),vy,labels,support)
        entry={'epoch':epoch,'weight':-rank[2],'val_macro_f1':rank[0],'val_top1':rank[1]};history.append(entry)
        if (*rank,-epoch)>best:
            best=(*rank,-epoch);save_checkpoint(directory/'best.pt',{'model':local.state_dict(),'spec':spec,'selection':entry})
        save_checkpoint(directory/'last.pt',{'model':local.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                        'spec':spec,'epoch':epoch,'rank':best,'history':history})
        save_csv(directory/'history.csv',history,list(entry))
        if epoch==1 or epoch%10==0:print(json.dumps({'stage':'adapted_rerank','seed':seed,**entry}),flush=True)
    chosen=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    result={'spec':spec,**chosen['selection'],'checkpoint_sha256':file_sha256(directory/'best.pt')}
    atomic_json(directory/'training_complete.json',result);return result


@torch.inference_mode()
def predict(directory,root,rows,model,head,local,processor,weight,device,spec):
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:raise ValueError('Test inference plan changed')
    atomic_json(directory/'spec.json',spec)
    path=directory/'predictions.jsonl';predictions=load_journal(path,rows);done=len(predictions)
    loader=DataLoader(Subset(MixedImages(root,rows),range(done,len(rows))),batch_size=8,shuffle=False,num_workers=4,collate_fn=collate_images)
    with path.open('ab') as handle:
        for step,(images,indices) in enumerate(loader):
            if indices!=list(range(done,done+len(images))):raise ValueError('Test prediction order differs')
            gx=encode_train(images,model,processor,device,(672,294));cx=encode_e2_tiles(images,model,processor,device)
            base=head(gx);g,gs=rerank(base,None,0.);r,rs=rerank(base,local_scores(local,cx,'classwise'),weight)
            for i,a,b,c,d in zip(indices,g.tolist(),r.tolist(),gs.tolist(),rs.tolist()):
                row={'relative_path':rows[i]['relative_path'],'global_ids':a,'rerank_ids':b,'global_scores':c,'rerank_scores':d}
                handle.write((json.dumps(row,allow_nan=False)+'\n').encode());predictions.append(row)
            handle.flush();os.fsync(handle.fileno());done+=len(images)
            if step==0 or (step+1)%100==0 or done==len(rows):print(json.dumps({'stage':'adapted_test','completed':done,'total':len(rows)}),flush=True)
    return predictions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','osv-train-root','osv-test-root','old-prepared','suite','adapted','models-root','baseline-external','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--aggregate',action='store_true')
    args=parser.parse_args();args.root=args.root.resolve()
    for name in ('prepared','osv_train_root','osv_test_root','old_prepared','suite','adapted','models_root','baseline_external','output'):
        setattr(args,name,relocate(getattr(args,name),args.root))
    separate_output(args.output,[args.prepared,args.osv_train_root,args.osv_test_root,args.old_prepared,
        args.suite,args.adapted,args.models_root,args.baseline_external,Path(__file__).parent])
    args.output.mkdir(parents=True,exist_ok=True)
    if args.aggregate:
        for seed in SEEDS:
            if load_json(args.output/f'seed_{seed}/complete.json')['seed']!=seed:
                raise ValueError('Seed task did not finish')
        results=[]
        for dataset in ('osv_test','old_test'):
            for variant in ('global','rerank'):
                metrics=[load_json(args.output/f'seed_{s}/{dataset}/{variant}/metrics.json') for s in SEEDS]
                results.append({'dataset':dataset,**summarize_results(variant,metrics)})
        save_csv(args.output/'test_mean_std.csv',results,list(results[0]))
        reference_old=next(r for r in read_csv(args.adapted/'test_mean_std.csv') if r['variant']=='lora_classwise_rerank')
        reference_osv=next(r for r in read_csv(args.baseline_external/'test_mean_std.csv') if r['variant']=='external_rerank')
        comparison=[]
        for dataset,ref in [('old_test',reference_old),('osv_test',reference_osv)]:
            result=next(r for r in results if r['dataset']==dataset and r['variant']=='rerank')
            for field in ('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99'):
                prior=ref[field+'_mean'];current=result[field+'_mean']
                prior=float(prior) if prior not in ('',None) else None
                comparison.append({'dataset':dataset,'metric':field,'baseline_mean':prior,
                    'adapted_mean':current,'change_percentage_points':100*(current-prior) if current is not None and prior is not None else None})
        save_csv(args.output/'comparison_five_metrics.csv',comparison,list(comparison[0]))
        atomic_json(args.output/'complete.json',{'results':results,'comparison':comparison,'seeds':list(SEEDS),'test_used_for_model_selection':False})
        return
    if args.seed is None:raise ValueError('Choose one seed task or aggregate')
    if not torch.cuda.is_available():raise RuntimeError('Request MIG35 GPU')
    torch.set_num_threads(2);device=torch.device('cuda');seed=args.seed;seed_everything(seed,True)
    labels,old_rows,support,old_data=load_prepared(args.old_prepared)
    proof=verify_sources(args.adapted,args.suite,labels,old_rows,old_data)
    prepared=load_json(args.prepared/'complete.json')
    if file_sha256(args.prepared/'manifest.csv')!=prepared['manifest_sha256']:raise ValueError('Spatial training manifest changed')
    osv=read_csv(args.prepared/'manifest.csv');rows=joint_rows(osv,old_rows)
    training_signature=canonical_hash(rows)
    directory=args.output/f'seed_{seed}';directory.mkdir(parents=True,exist_ok=True)
    input_root=directory/'input_bridge'
    bridge(input_root,{'old':args.root/'data/compressed_dataset','osv_train':args.osv_train_root,'osv_test':args.osv_test_root},args.root)
    head,old_local,old_state,_=load_heads(args.suite,args.adapted,seed,labels,device)
    head.requires_grad_(True)
    pretrained=download_model('streetclip',args.models_root);model,processor=load_encoder('streetclip',pretrained,device)
    attach_lora(model,old_state['spec']['config']);restore_adapters(model,old_state['adapters'])
    encoder_preflight(model,processor,head,old_rows,args.root/'data/compressed_dataset',device,labels,args.suite/f'lora/seed_{seed}/validation/predictions.csv')
    spec={'training_manifest':training_signature,'spatial_preparation_sha256':file_sha256(args.prepared/'complete.json'),
          'initial_model':proof[str(seed)],'source_sha256':file_sha256(Path(__file__)),
          'replay_images':sum(r['domain']=='old' for r in rows),'outputs':labels,'adapter_config':old_state['spec']['config'],
          'old_manifest_sha256':old_data['manifest_sha256'],'loss':'cosine CE with LA tau0.5; natural joint sampling',
          'model_selection':'OSV spatial validation only; old/OSV test excluded','cohorts':'Original dataset unique-image count'}
    global_choice=train_global(directory/'global',seed,model,head,processor,input_root,rows,labels,support,device,spec)
    state=torch.load(directory/'global/best.pt',map_location=device,weights_only=True)
    head.load_state_dict(state['head']);restore_adapters(model,state['adapters'])
    model.eval().requires_grad_(False);head.eval().requires_grad_(False)
    cache=directory/'adapted_features'
    meta=build_feature_cache(cache,input_root,rows,model,head,processor,device,
            {'training_manifest':training_signature,'global_checkpoint_sha256':global_choice['checkpoint_sha256'],
             'source_sha256':spec['source_sha256'],'seed':seed})
    gx,cx,y,_=split_features(cache,rows,'train',device);vx,vc,vy,_=split_features(cache,rows,'val',device)
    with torch.no_grad():base=head(gx);vbase=head(vx)
    counts=torch.bincount(y,minlength=len(labels))
    local_choice=train_local(directory/'local',seed,head,old_local,(cx,y,base),(vc,vy,vbase),labels,support,counts,device,
        {'global_checkpoint_sha256':global_choice['checkpoint_sha256'],'cache':meta['fingerprint'],'source':spec['source_sha256'],
         'initial_local_sha256':proof[str(seed)]['local_sha256']})
    local_state=torch.load(directory/'local/best.pt',map_location=device,weights_only=True)
    local=CountryHead(meta['dimension'],len(labels)).to(device);local.load_state_dict(local_state['model']);local.eval().requires_grad_(False)
    del gx,cx,y,vx,vc,vy,base,vbase,state,local_state;torch.cuda.empty_cache()
    atomic_json(directory/'selected_by_spatial_validation.json',{'global':global_choice,'local':local_choice,'tests_used':False})
    baseline=load_json(args.baseline_external/'complete.json')
    final_manifest=args.baseline_external/'external_final_manifest.csv'
    coverage=load_json(args.baseline_external/'external_final_coverage.json')
    if file_sha256(final_manifest)!=coverage['final_manifest_sha256']:raise ValueError('Frozen external test manifest changed')
    test_sets={'old_test':[dict(r,relative_path='old/'+r['relative_path']) for r in old_rows if r['split']=='test'],
               'osv_test':[dict(r,relative_path='osv_test/'+r['relative_path']) for r in read_csv(final_manifest)]}
    for name,test in test_sets.items():
        predictions=predict(directory/name,input_root,test,model,head,local,processor,local_choice['weight'],device,
            {'global_sha256':global_choice['checkpoint_sha256'],'local_sha256':local_choice['checkpoint_sha256'],
             'lambda':local_choice['weight'],'test_manifest':canonical_hash(test),'source':spec['source_sha256']})
        targets=torch.tensor([int(r['label_id']) for r in test],device=device)
        for variant in ('global','rerank'):
            ids=torch.tensor([r[variant+'_ids'] for r in predictions],device=device)
            scores=torch.tensor([r[variant+'_scores'] for r in predictions],device=device)
            m=evaluate(directory/name/variant,ids,scores,targets,test,labels,support,canonical_hash(test),seed)
            m.update(variant=variant,domain=name,adapted_on='OSV spatial train plus original train replay')
            atomic_json(directory/name/variant/'metrics.json',m)
    if verify_sources(args.adapted,args.suite,labels,old_rows,old_data)!=proof:raise ValueError('Original model inputs changed')
    atomic_json(directory/'complete.json',{'seed':seed,'global':global_choice,'local':local_choice,
        'original_inputs_unchanged':True,'old_test_samples':len(test_sets['old_test']),'osv_test_samples':len(test_sets['osv_test'])})


if __name__=='__main__':main()
