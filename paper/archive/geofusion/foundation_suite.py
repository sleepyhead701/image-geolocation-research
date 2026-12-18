"""Frozen SigLIP2/StreetCLIP/DINO comparison, selected only on validation."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from geobaseline.io import load_prepared,save_csv
from geobaseline.runtime import seed_everything
from .foundation_backbones import FOUNDATION_VERSION,MODELS,download_model,load_encoder,encode
from .foundation_cache import cache_features,RawImages
from .foundation_train import HEADS,source_fingerprint,train_head,test_head
from .residual_cache import atomic_json

DEFAULT_CONFIG={'epochs':100,'patience':10,'batch_size':512,'image_batch_size':16,'num_workers':4,
                'lr_linear':.003,'lr_cosine':.001,'weight_decay':.0001,'cosine_scale':25.,
                'deterministic':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['data-root','prepared','models-root','output','config']:
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    config=DEFAULT_CONFIG.copy();supplied=json.loads(Path(args.config).read_text())
    seeds=supplied.pop('seeds',[406,407,408]);encoders=supplied.pop('encoders',['siglip2','streetclip','dinov2'])
    if set(supplied)-set(config):raise ValueError('Unknown config keys')
    config.update(supplied)
    if any(not isinstance(config[k],int) or config[k]<1 for k in ['epochs','patience','batch_size','image_batch_size']):
        raise ValueError('Invalid positive integer config')
    if config['num_workers']<0 or not seeds or len(seeds)!=len(set(seeds)):
        raise ValueError('Invalid workers or seeds')
    if not encoders or len(encoders)!=len(set(encoders)) or set(encoders)-set(MODELS):
        raise ValueError('Invalid encoders')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('Use an allocated Slurm GPU')
    torch.set_num_threads(2);seed_everything(406,config['deterministic'])
    labels,rows,support,summary=load_prepared(args.prepared)
    if len(labels)!=124:raise ValueError('This experiment requires all 124 country labels')
    if args.smoke:
        rows=sum(([r for r in rows if r['split']==split][:8] for split in ['train','val','test']),[])
        config.update(epochs=2,patience=2,batch_size=8,image_batch_size=2,num_workers=0)
        seeds=[406]
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    plan={'version':FOUNDATION_VERSION,'encoders':{k:MODELS[k] for k in encoders},'heads':HEADS,
          'seeds':seeds,'config':config,'labels':labels,'manifest_sha256':summary['manifest_sha256'],
          'source_sha256':source_fingerprint(),'smoke_run':args.smoke,
          'primary_metric':'validation Macro-F1 averaged across seeds',
          'test_policy':'Evaluate all predefined heads after training; no test-based model selection',
          'missing_model_policy':'Provider-gated weights remain pending, never substituted; rerun resumes completed work'}
    prior=output/'experiment_plan.json'
    if prior.exists() and json.loads(prior.read_text())!=plan:raise ValueError('Use a new output for changed experiments')
    if not prior.exists() and any(p.name not in {'.suite.lock','environment-freeze.txt'} for p in output.iterdir()):
        raise ValueError('Refusing to overwrite a nonempty suite')
    atomic_json(prior,plan)
    if (output/'complete.json').exists():
        print(json.dumps({'stage':'already_complete','output':str(output)}),flush=True);return
    atomic_json(output/'environment.json',{'python':platform.python_version(),'torch':str(torch.__version__),
        'device':torch.cuda.get_device_name(device) if device.type=='cuda' else str(device),'smoke_run':args.smoke})
    validations=[];pending=[];available=[];model_dirs={};preflight=[]
    for encoder in encoders:
        atomic_json(output/'status.json',{'stage':'weights','encoder':encoder,'pending_models':pending})
        print(json.dumps({'stage':'weights','encoder':encoder}),flush=True)
        model_dir=download_model(encoder,args.models_root)
        if model_dir is None:
            pending.append(encoder)
            atomic_json(output/'pending_models.json',{'pending':pending,'reason':'provider_access_required'})
            print(json.dumps({'stage':'model_access_required','encoder':encoder,'continuing_available_models':True}),flush=True)
            continue
        # Fail fast on a bad loader/processor before extracting 50k images.
        model,processor=load_encoder(encoder,model_dir,device)
        image,_=RawImages(args.data_root,rows)[0]
        vector=encode(encoder,[image],model,processor,device)
        preflight.append({'encoder':encoder,'dimension':vector.shape[1],'finite':True,
                          'pretrained_weights_fully_loaded':True})
        atomic_json(output/'encoder_preflight.json',preflight)
        print(json.dumps({'stage':'encoder_preflight',**preflight[-1]}),flush=True)
        del model,processor,vector
        if device.type=='cuda':torch.cuda.empty_cache()
        model_dirs[encoder]=model_dir;available.append(encoder)
    for encoder in available:
        model_dir=model_dirs[encoder]
        directory=output/encoder
        cache=directory/'features'
        atomic_json(output/'status.json',{'stage':'feature_cache','encoder':encoder,'pending_models':pending})
        meta=cache_features(encoder,model_dir,args.data_root,rows,summary,cache,device,
            config['image_batch_size'],config['num_workers'],args.smoke)
        for head in HEADS:
            for seed in seeds:
                run=directory/head['name']/f'seed_{seed}'
                atomic_json(output/'status.json',{'stage':'training','encoder':encoder,'head':head['name'],
                    'seed':seed,'completed_training_runs':len(validations),'pending_models':pending})
                metrics=train_head(encoder=encoder,head=head,seed=seed,config=config,cache=cache,
                    cache_meta=meta,labels=labels,rows=rows,support=support,summary=summary,
                    output=run,device=device,smoke=args.smoke)
                validations.append({'encoder':encoder,'head':head['name'],'seed':seed,'directory':str(run),
                    'val_macro_f1':metrics['macro_f1_supported'],'val_top1':metrics['top1_accuracy'],
                    'checkpoint_epoch':metrics['checkpoint_epoch']})
                save_csv(output/'validation_summary.csv',validations,list(validations[0]))
    if not validations:
        atomic_json(output/'status.json',{'stage':'blocked_model_access','pending_models':pending})
        raise RuntimeError('No pretrained backbone is accessible')
    aggregated=[]
    for encoder in available:
        for head in HEADS:
            group=[r for r in validations if r['encoder']==encoder and r['head']==head['name']]
            aggregated.append({'encoder':encoder,'head':head['name'],'seeds':len(group),
                'val_macro_f1_mean':float(np.mean([r['val_macro_f1'] for r in group])),
                'val_top1_mean':float(np.mean([r['val_top1'] for r in group]))})
    chosen=max(aggregated,key=lambda r:(r['val_macro_f1_mean'],r['val_top1_mean']))
    seed_choice=max([r for r in validations if r['encoder']==chosen['encoder'] and r['head']==chosen['head']],
                     key=lambda r:(r['val_macro_f1'],r['val_top1']))
    atomic_json(output/'selected_by_validation.json',{'configuration':chosen,'deployment_seed':seed_choice,
        'criterion':'mean validation Macro-F1 across all seeds; never use test scores',
        'comparison_complete':not pending,'pending_models':pending})
    tests=[]
    for row in validations:
        atomic_json(output/'status.json',{'stage':'test','encoder':row['encoder'],'head':row['head'],
                    'seed':row['seed'],'completed_tests':len(tests),'pending_models':pending})
        metrics=test_head(directory=row['directory'],cache=output/row['encoder']/'features',labels=labels,
                          rows=rows,support=support,device=device,smoke=args.smoke)
        tests.append({k:metrics[k] for k in ['encoder','head','seed','checkpoint_epoch','top1_accuracy',
                    'top3_accuracy','top5_accuracy','macro_f1_supported','weighted_f1','unweighted_nll']})
        save_csv(output/'test_summary.csv',tests,list(tests[0]))
    means=[]
    for group in aggregated:
        results=[r for r in tests if r['encoder']==group['encoder'] and r['head']==group['head']]
        result={'encoder':group['encoder'],'head':group['head'],'seeds':len(results)}
        for key in ['top1_accuracy','top3_accuracy','top5_accuracy','macro_f1_supported','weighted_f1','unweighted_nll']:
            values=[r[key] for r in results]
            result[key+'_mean']=float(np.mean(values))
            result[key+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else 0.
        means.append(result)
    save_csv(output/'test_mean_std.csv',means,list(means[0]))
    report={'stage':'complete' if not pending else 'partial_complete','smoke_run':args.smoke,
            'completed_encoders':available,'pending_models':pending,'training_runs':len(validations),
            'tests':len(tests),'expected_training_runs':len(encoders)*len(HEADS)*len(seeds),
            'selection':chosen,'test_mean_std':means,'prototype_xai_enabled':False}
    atomic_json(output/('complete.json' if not pending else 'partial_complete.json'),report)
    atomic_json(output/'pending_models.json',{'pending':pending})
    atomic_json(output/'status.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
