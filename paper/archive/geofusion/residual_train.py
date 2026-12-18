"""Train only residual branches; the country baseline is immutable."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from geobaseline.data import class_weights
from geobaseline.evaluation import export_report
from geobaseline.io import file_sha256, save_csv
from geobaseline.metrics import summarize
from geobaseline.runtime import seed_everything, seed_worker
from geobaseline.train import save_checkpoint
from .residual import ResidualGeoFusion, RESIDUAL_VERSION
from .residual_cache import atomic_json
from .residual_data import ResidualDataset, move_batch


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    return {name:file_sha256(root/name) for name in [
        'geofusion/residual.py','geofusion/residual_train.py','geofusion/residual_data.py',
        'geofusion/residual_cache.py','geofusion/residual_suite.py','geofusion/residual_predict.py',
        'geobaseline/data.py','geobaseline/metrics.py','geobaseline/preprocessing.py',
        'geobaseline/model.py','geobaseline/evaluation.py']}


def make_loader(dataset, batch_size, workers, device, training=False, generator=None):
    return DataLoader(dataset,batch_size=batch_size,shuffle=training,num_workers=workers,
                      pin_memory=device.type=='cuda',worker_init_fn=seed_worker,
                      generator=generator if training else None)


def evaluate(model, loader, device, labels, support, amp=True):
    if model is not None:
        model.eval()
    k = len(labels)
    cm = np.zeros((k,k),np.int64)
    correct3, correct5 = np.zeros(k,np.int64),np.zeros(k,np.int64)
    nll, predictions = 0., []
    gate_stats = {name:{'present':0,'sum_gate':0.,'sum_abs_correction':0.} for name in ['sign','road']}
    with torch.inference_mode():
        for batch in loader:
            inputs, targets, indices = move_batch(batch,device)
            with torch.autocast(device.type,dtype=torch.float16,enabled=amp and device.type=='cuda'):
                logits, details = (model.forward_cached(**inputs,return_details=True) if model is not None
                                    else (inputs['base_logits'],{}))
            logits = logits.float()
            nll += F.cross_entropy(logits,targets,reduction='sum').item()
            top = logits.topk(min(5,k),dim=1).indices
            probabilities = logits.softmax(1).gather(1,top).cpu().tolist()
            t, p = targets.cpu().numpy(),top.cpu().numpy()
            np.add.at(cm,(t,p[:,0]),1)
            np.add.at(correct3,t,(p[:,:3]==t[:,None]).any(1))
            np.add.at(correct5,t,(p==t[:,None]).any(1))
            for i,target,ids,scores in zip(indices.tolist(),t.tolist(),p.tolist(),probabilities):
                predictions.append({'index':i,'label_id':target,'top_ids':ids,'top_scores':scores})
            for name, values in gate_stats.items():
                if name+'_gate' in details:
                    values['present'] += int(details[name+'_present'].sum().item())
                    values['sum_gate'] += float(details[name+'_gate'].sum().item())
                    values['sum_abs_correction'] += float(details[name+'_correction'].abs().mean(1).sum().item())
    metrics, per_class = summarize(cm,correct3,correct5,nll,labels,support)
    if len(predictions)!=len(loader.dataset) or len({p['index'] for p in predictions})!=len(predictions):
        raise RuntimeError('Missing or duplicate evaluation rows')
    predictions.sort(key=lambda p:p['index'])
    metrics['expected_split_samples'] = len(loader.dataset)
    metrics['gate_statistics'] = {name:{'present':v['present'],
        'mean_gate_when_present':v['sum_gate']/v['present'] if v['present'] else None,
        'mean_absolute_logit_correction_when_present':v['sum_abs_correction']/v['present'] if v['present'] else None}
        for name,v in gate_stats.items()}
    return metrics,per_class,cm,predictions


def train_epoch(model,loader,optimizer,scaler,weights,device,config):
    model.train()
    total, samples, updates, amp_skips, inactive = 0.,0,0,0,0
    for step,batch in enumerate(loader):
        inputs,targets,_ = move_batch(batch,device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type,dtype=torch.float16,enabled=config['amp'] and device.type=='cuda'):
            logits,details = model.forward_cached(**inputs,return_details=True)
            ce = (F.cross_entropy(logits.float(),targets,reduction='none')*weights[targets]).mean()
            penalty = sum(x.square().mean() for key,x in details.items() if key.endswith('_correction'))
            loss = ce+config['correction_l2']*penalty
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite residual loss')
        active = any(bool(x.any()) for key,x in details.items() if key.endswith('_present'))
        if active:
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],config['gradient_clip'])
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                amp_skips += 1
            else:
                updates += 1
        else:
            inactive += 1
        total += ce.item()*len(targets)
        samples += len(targets)
        if step==0 or (step+1)%100==0:
            print(json.dumps({'stage':'residual_batch','batch':step+1,'batches':len(loader),
                              'weighted_ce':ce.item(),'amp_skips':amp_skips}),flush=True)
    return {'train_weighted_ce':total/samples,'optimizer_steps':updates,'skipped_amp_steps':amp_skips,
            'inactive_batches':inactive,'grad_scale':scaler.get_scale()}


def train_variant(*, baseline, baseline_signature, labels, support, rows, data_root, features,
                  global_cache, cache_metadata, cue_metadata, variant, seed, config,
                  baseline_val, output, device, smoke=False):
    output = Path(output)
    complete = output/'training_complete.json'
    spec = {'version':RESIDUAL_VERSION,'seed':seed,'variant':variant,'config':config,
            'baseline_signature':baseline_signature,'baseline_sha256':cache_metadata['spec']['baseline_sha256'],
            'global_cache_fingerprint':cache_metadata['fingerprint'],'cue_cache_fingerprint':cue_metadata['fingerprint'],
            'implementation_sha256':source_fingerprint(),'smoke_run':smoke}
    output.mkdir(parents=True,exist_ok=True)
    prior = output/'experiment.json'
    if prior.exists() and json.loads(prior.read_text()) != spec:
        raise ValueError('Run provenance/config changed: '+str(output))
    if not prior.exists() and any(output.iterdir()):
        raise ValueError('Refusing to overwrite a nonempty experiment directory')
    atomic_json(prior,spec)
    atomic_json(output/'features_provenance.json',cue_metadata)
    if complete.exists():
        done = json.loads(complete.read_text())
        if file_sha256(output/'best.pt') != done['best_checkpoint_sha256']:
            raise ValueError('Completed checkpoint changed')
        print(json.dumps({'stage':'variant_already_trained','variant':variant['name'],'seed':seed}),flush=True)
        return done
    seed_everything(seed,config['deterministic'])
    last = output/'last.pt'
    # Each checkpoint is atomic, but a process may stop between the best/last
    # writes. Both carry complete optimizer state; recover the newer epoch.
    recovered = [(p,torch.load(p,map_location='cpu',weights_only=True))
                 for p in [last,output/'best.pt'] if p.exists()]
    if any(c.get('spec')!=spec or c.get('labels')!=labels for _,c in recovered):
        raise ValueError('Resume requires identical experiment provenance')
    resume = max(recovered,key=lambda x:x[1]['epoch'])[1] if recovered else None
    del recovered
    if resume and (resume.get('spec') != spec or resume.get('labels') != labels):
        raise ValueError('Resume requires identical experiment provenance')
    model = ResidualGeoFusion(baseline['model'],len(labels),use_signs=variant['use_signs'],
        use_road=variant['use_road'],gate_mode=variant['gate_mode'],pretrained_crop=resume is None,
        gate_bias=config['gate_bias'],max_delta=config['max_delta'],branch_dropout=config['branch_dropout'])
    subsets = {s:[r for r in rows if r['split']==s] for s in ['train','val','test']}
    datasets = {s:ResidualDataset(data_root,rr,features,global_cache,variant['use_signs'],
                                s=='train',config['crop_size']) for s,rr in subsets.items()}
    if resume:
        model.load_state_dict(resume['model'])
    else:
        data = datasets['train']
        ids = [data.feature_paths[r['relative_path']] for r in subsets['train']]
        road = data.road[ids]
        valid = road[:,-2]>0
        if valid.any():
            model.road_mean.copy_(torch.from_numpy(road[valid].mean(0)))
            model.road_std.copy_(torch.from_numpy(road[valid].std(0).clip(.05)))
    model.to(device)
    # Keep the crop group even during warm-up, then unfreeze it in set_phase.
    crop_ids = {id(p) for p in model.crop.parameters()}
    heads = [p for p in model.parameters() if p.requires_grad and id(p) not in crop_ids]
    groups = [{'params':heads,'lr':config['lr_head']}]
    if variant['use_signs']:
        groups.append({'params':list(model.crop.parameters()),'lr':config['lr_crop']})
    baseline_ids = {id(p) for p in model.baseline.parameters()}
    assert not any(id(p) in baseline_ids for g in groups for p in g['params'])
    optimizer = torch.optim.AdamW(groups,weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda',init_scale=1024.,enabled=config['amp'] and device.type=='cuda')
    generator = torch.Generator()
    loaders = {s:make_loader(data,config['batch_size'],config['num_workers'],device,s=='train',generator)
               for s,data in datasets.items()}
    weights = class_weights([int(r['train']) for r in support]).to(device)
    start,best,bad,history,selected_epoch = 0,baseline_val['macro_f1_supported'],0,[],0
    def state(epoch):
        model.assert_baseline_unchanged()
        return {'residual_version':RESIDUAL_VERSION,'spec':spec,'model':model.state_dict(),
                'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                'epoch':epoch,'labels':labels,'best_score':best,'bad_epochs':bad,'history':history,
                'selected_epoch':selected_epoch,'baseline_signature':baseline_signature}
    if resume:
        optimizer.load_state_dict(resume['optimizer'])
        scheduler.load_state_dict(resume['scheduler'])
        scaler.load_state_dict(resume['scaler'])
        start,best,bad,history = resume['epoch']+1,resume['best_score'],resume['bad_epochs'],resume['history']
        selected_epoch = resume['selected_epoch']
    else:
        model.eval()
        sample = next(iter(loaders['val']))
        inputs,_,_ = move_batch(sample,device)
        with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=config['amp'] and device.type=='cuda'):
            initialized = model.forward_cached(**inputs)
        if not torch.equal(initialized,inputs['base_logits'].float()):
            raise RuntimeError('Initial residual model differs from the genuine baseline logits')
        atomic_json(output/'initialization_verification.json',{'exact_logits_match':True,
                    'max_abs_difference':0.,'baseline_frozen':True,'baseline_signature':baseline_signature})
        save_checkpoint(output/'best.pt',state(-1))
        save_checkpoint(last,state(-1))
    del resume
    atomic_json(output/'config.json',config)
    for epoch in range(start,config['epochs']):
        if bad>=config['patience']:
            print(json.dumps({'stage':'early_stop','bad_epochs':bad}),flush=True)
            break
        seed_everything(seed+epoch,config['deterministic'])
        generator.manual_seed(seed+epoch)
        model.set_phase(epoch<config['head_only_epochs'])
        started = time.monotonic()
        print(json.dumps({'stage':'train_variant','variant':variant['name'],'seed':seed,'epoch':epoch+1,
                          'max_epochs':config['epochs']}),flush=True)
        train = train_epoch(model,loaders['train'],optimizer,scaler,weights,device,config)
        metrics,_,_,_ = evaluate(model,loaders['val'],device,labels,support,config['amp'])
        score = metrics['macro_f1_supported']
        improved = score>best
        if improved:
            best,bad,selected_epoch = score,0,epoch+1
        else:
            bad += 1
        entry = {'epoch':epoch+1,**train,'val_macro_f1_supported':score,'val_top1':metrics['top1_accuracy'],
                 'val_top3':metrics['top3_accuracy'],'val_top5':metrics['top5_accuracy'],
                 'val_nll':metrics['unweighted_nll'],'bad_epochs':bad,
                 'lr_head':optimizer.param_groups[0]['lr'],
                 'lr_crop':optimizer.param_groups[1]['lr'] if len(groups)>1 else None,
                 'seconds':time.monotonic()-started,'gate_statistics':metrics['gate_statistics']}
        scheduler.step()
        history.append(entry)
        if improved:
            save_checkpoint(output/'best.pt',state(epoch))
        save_checkpoint(last,state(epoch))
        atomic_json(output/'history.json',history)
        flat = [{k:v for k,v in row.items() if k!='gate_statistics'} for row in history]
        save_csv(output/'history.csv',flat,list(flat[0]))
        print(json.dumps(entry),flush=True)
    best_checkpoint = torch.load(output/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(best_checkpoint['model'])
    model.assert_baseline_unchanged()
    metrics,per_class,cm,predictions = evaluate(model,loaders['val'],device,labels,support,config['amp'])
    metrics.update({'split':'val','checkpoint_epoch':best_checkpoint['epoch']+1,'seed':seed,'variant':variant['name'],
                    'smoke_run':smoke,'partial_evaluation':smoke,'baseline_unchanged':True,
                    'best_checkpoint_sha256':file_sha256(output/'best.pt'),
                    'baseline_candidate_selected':best_checkpoint['epoch']==-1})
    export_report(output/'validation',metrics,per_class,cm,predictions,subsets['val'],labels,plots=not smoke)
    atomic_json(complete,metrics)
    print(json.dumps({'stage':'variant_training_complete','metrics':metrics}),flush=True)
    del model,optimizer,loaders,datasets,best_checkpoint
    if device.type=='cuda':
        torch.cuda.empty_cache()
    return metrics


def test_variant(*, output, baseline, labels, support, rows, data_root, features, global_cache, device, config, smoke=False):
    output = Path(output)
    # A metrics.json can exist before CSV/plot export finishes; only the final
    # atomic marker means the entire evaluation is safe to reuse after resume.
    done = output/'complete.json'
    checkpoint = torch.load(output/'best.pt',map_location='cpu',weights_only=True)
    spec = checkpoint['spec']
    digest = file_sha256(output/'best.pt')
    if done.exists():
        existing = json.loads(done.read_text())
        if existing.get('best_checkpoint_sha256') != digest:
            raise ValueError('Test results refer to different weights')
        return existing
    variant = spec['variant']
    model = ResidualGeoFusion(baseline['model'],len(labels),variant['use_signs'],variant['use_road'],
                             variant['gate_mode'],pretrained_crop=False,gate_bias=config['gate_bias'],
                             max_delta=config['max_delta'],branch_dropout=config['branch_dropout'])
    model.load_state_dict(checkpoint['model'])
    model.to(device).eval()
    model.assert_baseline_unchanged()
    rr = [r for r in rows if r['split']=='test']
    dataset = ResidualDataset(data_root,rr,features,global_cache,variant['use_signs'],False,config['crop_size'])
    loader = make_loader(dataset,config['batch_size'],config['num_workers'],device)
    metrics,per_class,cm,predictions = evaluate(model,loader,device,labels,support,config['amp'])
    metrics.update({'split':'test','checkpoint_epoch':checkpoint['epoch']+1,'seed':spec['seed'],
                    'variant':variant['name'],'best_checkpoint_sha256':digest,'smoke_run':smoke,
                    'partial_evaluation':smoke,'baseline_unchanged':True,
                    'baseline_candidate_selected':checkpoint['epoch']==-1,
                    'global_cache_fingerprint':spec['global_cache_fingerprint'],
                    'selection_policy':'validation Macro-F1, including the baseline epoch-0 candidate'})
    # Explicitly store the real manifest, separately from cache fingerprints.
    cache = json.loads((Path(global_cache)/'cache.json').read_text())
    metrics['manifest_sha256'] = cache['spec']['manifest_sha256']
    export_report(output/'test',metrics,per_class,cm,predictions,rr,labels,plots=not smoke)
    atomic_json(output/'complete.json',metrics)
    del model,checkpoint
    if device.type=='cuda':
        torch.cuda.empty_cache()
    return metrics
