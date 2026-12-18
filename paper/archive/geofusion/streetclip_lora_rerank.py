"""Freeze each LoRA-672 checkpoint and learn a candidate-specific E2 reranker.

All global and local embeddings use that seed's adapted encoder. Crop UI masks
are applied in the original frame exactly once. Only the local head is trained.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from geobaseline.io import file_sha256, load_json, load_prepared, read_csv, save_csv
from geobaseline.metrics import BUCKETS
from geobaseline.runtime import seed_everything
from geobaseline.train import save_checkpoint
from .cache import canonical_hash
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages, collate_images
from .foundation_train import CountryHead, classifier_loss
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora, encode_train, restore_adapters
from .streetclip_extensions import SEEDS, summarize_results
from .streetclip_lora_xai import relocate
from .streetclip_rerank import local_scores, rerank, rank_report, select_weight, evaluate, WEIGHTS
from .streetclip_views import encode_e2_tiles


GLOBAL_SIZE=(672,294)
CONFIG={'epochs':60,'batch_size':512,'lr':.001,'weight_decay':.0001,
        'eta_min':1e-5,'train_weight':.5,'tau':.5,'method':'classwise'}


def cache_fingerprint(rows, manifest, checkpoint_sha, weights, seed):
    from . import streetclip_adapt, streetclip_views
    from geobaseline import preprocessing
    return {'manifest_sha256':manifest,'paths_sha256':canonical_hash([r['relative_path'] for r in rows]),
            'checkpoint_sha256':checkpoint_sha,'seed':seed,'pretrained_weights':weights,
            'global_width_height':list(GLOBAL_SIZE),'crop_canvas':336,'crop_count':4,
            'crop_fraction':.65,'crop_overlap':.30,'masking':'UI once before cropping',
            'normalization':'L2 per image and per crop; no fitted dataset statistics',
            'source_sha256':file_sha256(Path(__file__)),
            'adapt_source_sha256':file_sha256(Path(streetclip_adapt.__file__)),
            'views_source_sha256':file_sha256(Path(streetclip_views.__file__)),
            'preprocessing_sha256':file_sha256(Path(preprocessing.__file__))}


@torch.inference_mode()
def build_cache(directory, rows, data_root, model, processor, device, spec, *, workers=4, batch_size=8):
    """Commit both arrays before progress; an incomplete batch is safe to overwrite."""
    directory.mkdir(parents=True,exist_ok=True)
    fingerprint=canonical_hash(spec)
    spec_path=directory/'spec.json'
    if spec_path.exists() and load_json(spec_path)!=spec:
        raise ValueError('Adapted cache specification changed')
    atomic_json(spec_path,spec)
    marker=directory/'complete.json'
    if marker.exists():
        meta=load_json(marker)
        if meta['fingerprint']!=fingerprint or meta['images']!=len(rows):
            raise ValueError('Cache belongs to a different model or dataset')
        for name,sha in meta['sha256'].items():
            if file_sha256(directory/name)!=sha:raise ValueError('Cached features changed')
        return meta
    progress_path=directory/'progress.json'
    progress=load_json(progress_path) if progress_path.exists() else {'completed':0,'fingerprint':fingerprint}
    if progress['fingerprint']!=fingerprint:raise ValueError('Resume cache fingerprint differs')
    done=progress['completed']
    if not 0<=done<=len(rows):raise ValueError('Invalid cache progress')
    global_path,crop_path=directory/'global.npy',directory/'crops.npy'
    gx=np.load(global_path,mmap_mode='r+') if global_path.exists() else None
    cx=np.load(crop_path,mmap_mode='r+') if crop_path.exists() else None
    if done and (gx is None or cx is None):raise ValueError('Committed cache is missing an array')
    loader=DataLoader(Subset(RawImages(data_root,rows),range(done,len(rows))),batch_size=batch_size,
                      shuffle=False,num_workers=workers,collate_fn=collate_images)
    print(json.dumps({'stage':'adapted_cache','seed':spec['seed'],'resumed_images':done,'total':len(rows)}),flush=True)
    for step,(images,indices) in enumerate(loader):
        if indices!=list(range(done,done+len(images))):raise ValueError('Image cache order changed')
        global_values=encode_train(images,model,processor,device,GLOBAL_SIZE).float().cpu().numpy()
        crop_values=encode_e2_tiles(images,model,processor,device).float().cpu().numpy()
        n,d=global_values.shape
        if crop_values.shape!=(n,4,d) or not np.isfinite(global_values).all() or not np.isfinite(crop_values).all():
            raise ValueError('Invalid adapted image or crop embeddings')
        if not (np.allclose(np.linalg.norm(global_values,axis=1),1,atol=.001)
                and np.allclose(np.linalg.norm(crop_values,axis=2),1,atol=.001)):
            raise ValueError('Expected unit-normalized features')
        if gx is None:gx=np.lib.format.open_memmap(global_path,mode='w+',dtype='float32',shape=(len(rows),d))
        if cx is None:cx=np.lib.format.open_memmap(crop_path,mode='w+',dtype='float32',shape=(len(rows),4,d))
        if gx.shape!=(len(rows),d) or cx.shape!=(len(rows),4,d):raise ValueError('Cache array shape changed')
        gx[done:done+n]=global_values;cx[done:done+n]=crop_values
        gx.flush();cx.flush()
        done+=n
        atomic_json(progress_path,{'completed':done,'fingerprint':fingerprint})
        if step==0 or (step+1)%100==0 or done==len(rows):
            print(json.dumps({'stage':'adapted_cache','seed':spec['seed'],'completed':done,'total':len(rows)}),flush=True)
    if done!=len(rows) or gx is None:raise ValueError('Feature extraction is incomplete')
    atomic_json(directory/'paths.json',[r['relative_path'] for r in rows])
    meta={'spec':spec,'fingerprint':fingerprint,'images':done,'dimension':gx.shape[-1],
          'sha256':{name:file_sha256(directory/name) for name in ('global.npy','crops.npy','paths.json')}}
    atomic_json(marker,meta)
    del gx,cx
    return meta


def split_cache(directory, rows, device, split):
    if load_json(directory/'paths.json')!=[r['relative_path'] for r in rows]:
        raise ValueError('Cache paths differ from the manifest order')
    ids=[i for i,r in enumerate(rows) if r['split']==split]
    records=[rows[i] for i in ids]
    gx=torch.from_numpy(np.load(directory/'global.npy',mmap_mode='r')[ids].copy()).to(device)
    cx=torch.from_numpy(np.load(directory/'crops.npy',mmap_mode='r')[ids].copy()).to(device)
    y=torch.tensor([int(r['label_id']) for r in records],device=device)
    return gx,cx,y,records


@torch.inference_mode()
def encoder_preflight(model, processor, head, rows, data_root, device, labels, original_predictions):
    records=[r for r in rows if r['split']=='val'][:16]
    images=[RawImages(data_root,[r])[0][0] for r in records]
    features=torch.cat([encode_train(images[i:i+8],model,processor,device,GLOBAL_SIZE)
                        for i in range(0,len(images),8)])
    logits=head(features)
    saved={r['relative_path']:r for r in read_csv(original_predictions)}
    for row,ids in zip(records,logits.topk(5,dim=1).indices.cpu().tolist()):
        old=saved[row['relative_path']]
        if labels[ids[0]]!=old['predicted_label'] or set(labels[i] for i in ids)!=set(json.loads(old['top5_labels'])):
            raise ValueError('Actual GPU preprocessing failed checkpoint prediction replay')
    crops=encode_e2_tiles(images[:2],model,processor,device)
    if crops.shape!=(2,4,features.shape[-1]) or not torch.isfinite(crops).all():
        raise ValueError('Actual GPU adapted-crop preflight failed')
    return {'validation_images':len(records),'predictions_match':True,
            'crop_shape':list(crops.shape),'gpu':torch.cuda.get_device_name(device)}


@torch.no_grad()
def verify_replay(logits, records, source, labels, support):
    saved={r['relative_path']:r for r in read_csv(source/'predictions.csv')}
    if set(saved)!={r['relative_path'] for r in records}:raise ValueError('Original predictions cover a different split')
    top=logits.topk(5,dim=1).indices.cpu().tolist()
    mismatches=[]
    for row,ids in zip(records,top):
        old=saved[row['relative_path']]
        if labels[ids[0]]!=old['predicted_label'] or set(labels[i] for i in ids)!=set(json.loads(old['top5_labels'])):
            mismatches.append(row['relative_path'])
    if mismatches:raise ValueError(f'LoRA replay differs from saved predictions: {mismatches[:5]}')
    y=torch.tensor([int(r['label_id']) for r in records],device=logits.device)
    metrics=rank_report(logits.topk(5,dim=1).indices,y,labels,support)[0]
    expected=load_json(source/'metrics.json')
    for field in ('top1_accuracy','top5_accuracy','macro_f1_supported'):
        if abs(metrics[field]-expected[field])>1e-12:raise ValueError('LoRA global metrics failed exact replay')
    for group in ('1-19','20-99'):
        if abs(metrics['cohorts_by_unique_image_count'][group]['macro_f1_supported']-
               expected['cohorts_by_unique_image_count'][group]['macro_f1_supported'])>1e-12:
            raise ValueError('LoRA cohort metrics failed exact replay')
    return {'images':len(records),'top1_mismatches':0,'top5_set_mismatches':0,'five_metrics_match':True}


def fit_reranker(directory, seed, train, validation, labels, support, device, provenance, config=None):
    config=dict(CONFIG if config is None else config)
    spec={'seed':seed,'config':config,'weights':list(WEIGHTS),'provenance':provenance,
          'selection':'validation Macro-F1, Top-1, lower lambda, earlier epoch; epoch0/lambda0 included'}
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:
        raise ValueError('Reranker resume plan changed')
    atomic_json(directory/'spec.json',spec)
    marker=directory/'training_complete.json'
    if marker.exists():
        complete=load_json(marker)
        if complete['spec']!=spec or complete['checkpoint_sha256']!=file_sha256(directory/'best.pt'):
            raise ValueError('Completed reranker provenance changed')
        return complete
    x,y,base=train;vx,vy,vbase=validation
    seed_everything(seed,True)
    head=CountryHead(x.shape[-1],len(labels)).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=config['eta_min'])
    counts=torch.tensor([int(r['train']) for r in support],device=device)
    best_path,last_path=directory/'best.pt',directory/'last.pt'
    if last_path.exists():
        last=torch.load(last_path,map_location=device,weights_only=True)
        if last['spec']!=spec:raise ValueError('Local head checkpoint plan changed')
        head.load_state_dict(last['model']);optimizer.load_state_dict(last['optimizer']);scheduler.load_state_dict(last['scheduler'])
        history,best=last['history'],tuple(last['best_rank'])
        selection=last['selection'];start=last['epoch']+1
    else:
        baseline=rank_report(vbase.topk(5,dim=1).indices,vy,labels,support)[0]
        best=(baseline['macro_f1_supported'],baseline['top1_accuracy'],0.,0)
        selection={'epoch':0,'weight':0.,'val_macro_f1':best[0],'val_top1':best[1]}
        history=[selection];start=1
        save_checkpoint(best_path,{'model':head.state_dict(),'spec':spec,'selection':selection})
    for epoch in range(start,config['epochs']+1):
        # A reproducible per-epoch order also survives interruption without fitted statistics.
        seed_everything(seed+epoch,True)
        head.train()
        for ids in torch.randperm(len(y),device=device).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            combined=base[ids]+config['train_weight']*local_scores(head,x[ids],config['method'])
            loss=classifier_loss(combined,y[ids],'logit_adjusted',counts,config['tau'])
            if not torch.isfinite(loss):raise ValueError('Non-finite local head loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5.);optimizer.step()
        scheduler.step();head.eval()
        with torch.no_grad():
            rank=select_weight(vbase,local_scores(head,vx,config['method']),vy,labels,support)
        score=(*rank,-epoch)
        entry={'epoch':epoch,'weight':-rank[2],'val_macro_f1':rank[0],'val_top1':rank[1]}
        history.append(entry)
        if score>best:
            best=score;selection=entry
            save_checkpoint(best_path,{'model':head.state_dict(),'spec':spec,'selection':selection})
        save_checkpoint(last_path,{'model':head.state_dict(),'optimizer':optimizer.state_dict(),
                        'scheduler':scheduler.state_dict(),'spec':spec,'epoch':epoch,
                        'history':history,'best_rank':best,'selection':selection})
        save_csv(directory/'validation_history.csv',history,list(history[0]))
        if epoch==1 or epoch%10==0:
            print(json.dumps({'stage':'classwise_head','seed':seed,**entry}),flush=True)
    result={'spec':spec,**selection,'checkpoint_sha256':file_sha256(best_path)}
    atomic_json(marker,result)
    return result


def paired_changes(base_ids, reranked_ids, y, support, seed):
    sizes=torch.tensor([int(r['unique_images']) for r in support],device=y.device)[y]
    before,after=base_ids[:,0]==y,reranked_ids[:,0]==y
    for name,low,high in [('all',1,float('inf')),*BUCKETS]:
        mask=(sizes>=low)&(sizes<=high)
        fixed=int((mask&~before&after).sum());harmed=int((mask&before&~after).sum())
        yield {'seed':seed,'cohort':name,'samples':int(mask.sum()),'wrong_to_correct':fixed,
               'correct_to_wrong':harmed,'net_correct':fixed-harmed}


def five_deltas(baseline,combined):
    values={field:100*(combined[field]-baseline[field]) for field in ('top1_accuracy','top5_accuracy','macro_f1_supported')}
    for group in ('1-19','20-99'):
        values[f'macro_f1_{group}']=100*(combined['cohorts_by_unique_image_count'][group]['macro_f1_supported']-
                                      baseline['cohorts_by_unique_image_count'][group]['macro_f1_supported'])
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','suite','models-root','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    args.root=args.root.resolve()
    for name in ('prepared','suite','models_root','output'):
        setattr(args,name,relocate(getattr(args,name),args.root))
    if args.output.resolve().is_relative_to(args.suite.resolve()) or args.suite.resolve().is_relative_to(args.output.resolve()):
        raise ValueError('Keep new output separate from every previous run')
    if not torch.cuda.is_available():raise RuntimeError('Request a Slurm MIG GPU')
    torch.set_num_threads(2);device=torch.device('cuda')
    labels,rows,support,dataset=load_prepared(args.prepared)
    if len(labels)!=124 or len(rows)!=49996 or dataset['split_counts']!={'train':34997,'val':7495,'test':7504}:
        raise ValueError('Use the complete visual-grouped split')
    selected=load_json(args.suite/'selected_input.json')
    if (selected['width'],selected['height'])!=GLOBAL_SIZE:raise ValueError('Expected LoRA 672 checkpoints')
    from . import streetclip_adapt
    from . import streetclip_views
    pretrained=download_model('streetclip',args.models_root)
    weights=load_json(pretrained/'verified_weights.json')
    states={};sha={}
    for seed in SEEDS:
        source=args.suite/f'lora/seed_{seed}'
        sha[str(seed)]=file_sha256(source/'best.pt')
        if sha[str(seed)]!=load_json(source/'complete.json')['checkpoint_sha256']:
            raise ValueError('LoRA checkpoint changed')
        state=torch.load(source/'best.pt',map_location='cpu',weights_only=True)
        spec=state['spec']
        if (spec['method']!='lora' or spec['seed']!=seed or spec['size']!=list(GLOBAL_SIZE)
            or spec['manifest_sha256']!=dataset['manifest_sha256'] or spec['initial_head']['labels']!=labels
            or spec['source_sha256']!=file_sha256(Path(streetclip_adapt.__file__))):
            raise ValueError('LoRA checkpoint, training implementation or dataset differs')
        cache_meta=load_json(relocate(selected['cache'],args.root)/'complete.json')
        if cache_meta['spec']['weights']!=weights or cache_meta['fingerprint']!=spec['cache']:
            raise ValueError('Pretrained encoder differs from LoRA initialization')
        states[seed]=state
    plan={'manifest_sha256':dataset['manifest_sha256'],'checkpoint_sha256':sha,'seeds':list(SEEDS),
          'config':CONFIG,'global_width_height':list(GLOBAL_SIZE),'local_view':'four E2 crops 336 x 336 using the same adapted encoder per seed',
          'subsampled':False,'split_counts':dataset['split_counts'],'source_sha256':file_sha256(Path(__file__)),
          'views_sha256':file_sha256(Path(streetclip_views.__file__)),
          'policy':'Train local head on train; select epoch/lambda on validation; evaluate the fixed test once',
          'top5_policy':'Candidate set fixed by the LoRA global head; Top-5 cannot change'}
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json')!=plan:
        raise ValueError('Changed experiment; choose a separate output')
    atomic_json(args.output/'experiment.json',plan)
    if (args.output/'complete.json').exists():return
    results={'lora_global':[],'lora_classwise_rerank':[]};changes=[];deltas=[];selections=[]
    for seed,state in states.items():
        seed_everything(seed,True)
        source=args.suite/f'lora/seed_{seed}'
        seed_out=args.output/f'seed_{seed}'
        cache=args.output/f'features/seed_{seed}'
        spec=cache_fingerprint(rows,dataset['manifest_sha256'],sha[str(seed)],weights,seed)
        model,processor=load_encoder('streetclip',pretrained,device)
        attach_lora(model,state['spec']['config']);restore_adapters(model,state['adapters'])
        model.eval().requires_grad_(False)
        initial=state['spec']['initial_head']
        dimension=state['head']['linear.weight'].shape[1]
        head=CountryHead(dimension,len(labels),initial['head']['kind'],initial['config']['cosine_scale']).to(device)
        head.load_state_dict(state['head']);head.eval().requires_grad_(False)
        seed_out.mkdir(parents=True,exist_ok=True)
        atomic_json(seed_out/'gpu_preflight.json',encoder_preflight(model,processor,head,rows,
                    args.root/'data/compressed_dataset',device,labels,source/'validation/predictions.csv'))
        meta=build_cache(cache,rows,args.root/'data/compressed_dataset',model,processor,device,spec)
        del model,processor;torch.cuda.empty_cache()
        if meta['dimension']!=dimension:raise ValueError('Cache and classifier dimensions differ')
        gx,x,y,_=split_cache(cache,rows,device,'train')
        vx,cx,vy,val_rows=split_cache(cache,rows,device,'val')
        with torch.no_grad():base=head(gx);vbase=head(vx)
        replay=verify_replay(vbase,val_rows,source/'validation',labels,support)
        seed_out.mkdir(parents=True,exist_ok=True)
        atomic_json(seed_out/'validation_replay.json',replay)
        selection=fit_reranker(seed_out/'classwise',seed,(x,y,base),(cx,vy,vbase),labels,support,device,
                              {'checkpoint_sha256':sha[str(seed)],'cache_fingerprint':meta['fingerprint'],
                               'manifest_sha256':dataset['manifest_sha256']})
        selections.append({'seed':seed,**{key:selection[key] for key in ('epoch','weight','val_macro_f1','val_top1')}})
        del gx,x,y,vx,cx,vy,base,vbase
        gx,x,y,test_rows=split_cache(cache,rows,device,'test')
        with torch.no_grad():base=head(gx)
        atomic_json(seed_out/'test_replay.json',verify_replay(base,test_rows,source/'test',labels,support))
        local=CountryHead(meta['dimension'],len(labels)).to(device)
        chosen=torch.load(seed_out/'classwise/best.pt',map_location=device,weights_only=True)
        if chosen['spec']!=selection['spec']:raise ValueError('Selected local head specification changed')
        local.load_state_dict(chosen['model']);local.eval()
        with torch.no_grad():
            base_ids,base_scores=rerank(base,None,0.)
            ids,scores=rerank(base,local_scores(local,x,'classwise'),selection['weight'])
        if not torch.equal(base_ids.sort(1).values,ids.sort(1).values):raise ValueError('Rerank changed global Top-5 candidates')
        metrics=[]
        for variant,top,score in [('lora_global',base_ids,base_scores),('lora_classwise_rerank',ids,scores)]:
            m=evaluate(seed_out/variant/'test',top,score,y,test_rows,labels,support,dataset['manifest_sha256'],seed)
            m.update(variant=variant,global_checkpoint_sha256=sha[str(seed)],subsampled=False)
            atomic_json(seed_out/variant/'test/metrics.json',m)
            results[variant].append(m);metrics.append(m)
        if metrics[0]['top5_accuracy']!=metrics[1]['top5_accuracy']:raise ValueError('Top-5 accuracy changed')
        changes.extend(paired_changes(base_ids,ids,y,support,seed))
        deltas.append({'seed':seed,**five_deltas(*metrics)})
        atomic_json(seed_out/'complete.json',{'global_checkpoint_sha256':sha[str(seed)],'selection':selections[-1],
                    'top5_preserved':True,'results':metrics})
        del head,local,gx,x,y,base,base_ids,base_scores,ids,scores;torch.cuda.empty_cache()
    if any(file_sha256(args.suite/f'lora/seed_{s}/best.pt')!=sha[str(s)] for s in SEEDS):
        raise ValueError('An original LoRA checkpoint was modified')
    summary=[summarize_results(variant,values) for variant,values in results.items()]
    save_csv(args.output/'test_mean_std.csv',summary,list(summary[0]))
    save_csv(args.output/'paired_changes.csv',changes,list(changes[0]))
    save_csv(args.output/'deltas_percentage_points.csv',deltas,list(deltas[0]))
    save_csv(args.output/'selected_by_validation.csv',selections,list(selections[0]))
    comparison=[]
    for field in ('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99'):
        comparison.append({'metric':field,'lora_global_mean':summary[0][field+'_mean'],
                           'lora_rerank_mean':summary[1][field+'_mean'],
                           'change_percentage_points':100*(summary[1][field+'_mean']-summary[0][field+'_mean'])})
    save_csv(args.output/'comparison_five_metrics.csv',comparison,list(comparison[0]))
    atomic_json(args.output/'complete.json',{'plan':plan,'results':summary,'comparison_five_metrics':comparison,
                'original_checkpoints_unchanged':True,'global_replay_passed_all_seeds':True,'top5_preserved_all_seeds':True})
    print(json.dumps({'stage':'complete','results':summary,'comparison_five_metrics':comparison}),flush=True)


if __name__=='__main__':main()
