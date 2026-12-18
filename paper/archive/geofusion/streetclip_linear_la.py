"""Linear classifiers trained with CE or prior-adjusted CE on cached features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np
import torch

from geobaseline.io import load_json, load_prepared, file_sha256, save_csv
from .cache import canonical_hash
from .foundation_train import train_head, test_head
from .prototype_suite import verify_cache
from .residual_cache import atomic_json
from .streetclip_extensions import SEEDS, summarize_results
from .streetclip_lora_xai import relocate


HEADS=[{'name':'linear_ce','kind':'linear','loss':'ce','tau':0.},
       *[{'name':'linear_la_tau'+tag,'kind':'linear','loss':'logit_adjusted','tau':tau}
         for tag,tau in [('025',.25),('05',.5),('075',.75),('1',1.)]]]


def validate_adapted_source(source, rows, manifest, seed, checkpoint_sha):
    meta=load_json(source/'complete.json')
    spec=meta['spec']
    if (spec['manifest_sha256']!=manifest or spec['seed']!=seed
            or spec['checkpoint_sha256']!=checkpoint_sha
            or spec['global_width_height']!=[672,294] or meta['images']!=len(rows)):
        raise ValueError('Adapted features belong to a different seed, checkpoint or split')
    for name in ('global.npy','paths.json'):
        if file_sha256(source/name)!=meta['sha256'][name]:raise ValueError('Adapted feature bytes changed')
    if load_json(source/'paths.json')!=[r['relative_path'] for r in rows]:
        raise ValueError('Adapted feature row order differs from the full manifest')
    array=np.load(source/'global.npy',mmap_mode='r')
    if array.shape!=(len(rows),meta['dimension']) or array.dtype!=np.float32:
        raise ValueError('Invalid adapted feature shape or dtype')
    return meta


def adapted_view(source, destination, rows, manifest, seed, checkpoint_sha):
    """Copy only global embeddings into an isolated standard head-cache interface."""
    original=validate_adapted_source(source,rows,manifest,seed,checkpoint_sha)
    spec={'source_kind':'LoRA672 global embeddings','source_cache_fingerprint':original['fingerprint'],
          'manifest_sha256':manifest,'seed':seed,'checkpoint_sha256':checkpoint_sha,
          'source_sha256':file_sha256(Path(__file__)),
          'source_global_sha256':original['sha256']['global.npy'],
          'source_paths_sha256':original['sha256']['paths.json']}
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'spec.json').exists() and load_json(destination/'spec.json')!=spec:
        raise ValueError('Classifier cache view specification changed')
    atomic_json(destination/'spec.json',spec)
    for src_name,dst_name in [('global.npy','features.npy'),('paths.json','paths.json')]:
        target=destination/dst_name
        expected=original['sha256'][src_name]
        if target.exists():
            if file_sha256(target)!=expected:raise ValueError('Copied classifier input changed')
        else:
            temporary=target.with_name(target.name+'.copy.tmp')
            shutil.copyfile(source/src_name,temporary)
            if file_sha256(temporary)!=expected:raise ValueError('Feature copy checksum differs')
            temporary.replace(target)
    meta={'spec':spec,'fingerprint':canonical_hash(spec),'images':len(rows),
          'dimension':original['dimension'],'sha256':{
              'features.npy':original['sha256']['global.npy'],'paths.json':original['sha256']['paths.json']}}
    atomic_json(destination/'complete.json',meta)
    return meta


def matched_config(checkpoint, labels, manifest, seed):
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    spec=state['spec']
    if (spec['seed']!=seed or spec['manifest_sha256']!=manifest or spec['labels']!=labels
            or spec['head']['kind']!='linear' or spec['head']['loss']!='ce' or spec['smoke_run']):
        raise ValueError('Expected the original full-data linear CE control')
    config=dict(spec['config'])
    if config.get('train_sampling')!='natural_replacement' or config['epochs']!=100 or config['patience']!=101:
        raise ValueError('Linear CE reference has a different training protocol')
    return config


def tail_diagnostics(metrics, per_class):
    result={}
    for group,lo,hi in [('1-19',1,19),('20-99',20,99)]:
        rr=[r for r in per_class if lo<=int(r['unique_images'])<=hi and int(r['eval_support'])>0]
        result[group]={'macro_precision':mean(float(r['precision']) for r in rr),
                       'macro_recall':mean(float(r['recall']) for r in rr),
                       'top1_accuracy':metrics['cohorts_by_unique_image_count'][group]['top1_accuracy']}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','frozen','adapted','lora-suite','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args();args.root=args.root.resolve()
    for name in ('prepared','frozen','adapted','lora_suite','output'):
        setattr(args,name,relocate(getattr(args,name),args.root))
    if any(args.output.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(args.output.resolve())
           for p in (args.frozen,args.adapted,args.lora_suite)):
        raise ValueError('Use an output separate from all existing experiments')
    if not torch.cuda.is_available():raise RuntimeError('Request a Slurm MIG GPU')
    torch.set_num_threads(2);device=torch.device('cuda')
    labels,rows,support,dataset=load_prepared(args.prepared)
    if len(labels)!=124 or len(rows)!=49996 or dataset['split_counts']!={'train':34997,'val':7495,'test':7504}:
        raise ValueError('Use the complete new visual-grouped split')
    manifest=dataset['manifest_sha256']
    frozen_cache=args.frozen/'features'
    frozen_meta=verify_cache(frozen_cache,'streetclip',manifest)
    if frozen_meta['spec']['view']['canvas_width_height']!=[672,294] or frozen_meta['images']!=len(rows):
        raise ValueError('Expected complete frozen 672 embeddings')
    if load_json(frozen_cache/'paths.json')!=[r['relative_path'] for r in rows]:
        raise ValueError('Frozen cache order differs from the new split')
    configs={};checkpoint_sha={}
    for seed in SEEDS:
        reference=args.frozen/f'linear_natural/seed_{seed}'
        if file_sha256(reference/'best.pt')!=load_json(reference/'training_complete.json')['checkpoint_sha256']:
            raise ValueError('Original linear CE reference changed')
        configs[seed]=matched_config(reference/'best.pt',labels,manifest,seed)
        checkpoint=args.lora_suite/f'lora/seed_{seed}/best.pt'
        checksum=file_sha256(checkpoint)
        if checksum!=load_json(checkpoint.parent/'complete.json')['checkpoint_sha256']:
            raise ValueError('Original LoRA checkpoint changed')
        checkpoint_sha[str(seed)]=checksum
        validate_adapted_source(args.adapted/f'features/seed_{seed}',rows,manifest,seed,checksum)
    if not all(config==configs[SEEDS[0]] for config in configs.values()):
        raise ValueError('Seed controls have different training budgets')
    plan={'manifest_sha256':manifest,'split_counts':dataset['split_counts'],'heads':HEADS,'seeds':list(SEEDS),
          'config':configs[SEEDS[0]],'source_sha256':file_sha256(Path(__file__)),
          'frozen_cache_fingerprint':frozen_meta['fingerprint'],'lora_checkpoint_sha256':checkpoint_sha,
          'families':['frozen672','lora672'],'training':'Linear head only; cached encoders fixed',
          'selection':'Epoch: first maximum validation Macro-F1. Tau: mean validation Macro-F1, then mean Top-1, then lower tau',
          'loss':'CE(linear logits + tau * log(train class prior), target)',
          'inference':'Raw linear logits, without applying the class prior a second time',
          'comparison':'Linear CE tau=0 versus linear LA; rerank and encoders are unchanged'}
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json')!=plan:
        raise ValueError('Experiment plan changed; use a new output directory')
    atomic_json(args.output/'experiment.json',plan)
    if (args.output/'complete.json').exists():return
    inputs={};validation=[];runs=[]
    for family in ('frozen672','lora672'):
        for seed in SEEDS:
            if family=='frozen672':cache,meta=frozen_cache,frozen_meta
            else:
                cache=args.output/f'input_views/lora672/seed_{seed}'
                meta=adapted_view(args.adapted/f'features/seed_{seed}',cache,rows,manifest,seed,checkpoint_sha[str(seed)])
            inputs[(family,seed)]=(cache,meta)
            for head in HEADS:
                directory=args.output/f'{family}/{head["name"]}/seed_{seed}'
                training_config=dict(configs[seed],feature_family=family,
                    adapted_encoder_checkpoint_sha256=checkpoint_sha[str(seed)] if family=='lora672' else None)
                metrics=train_head(encoder='streetclip',head=head,seed=seed,config=training_config,cache=cache,
                    cache_meta=meta,labels=labels,rows=rows,support=support,summary=dataset,
                    output=directory,device=device)
                validation.append({'family':family,'head':head['name'],'tau':head['tau'],'seed':seed,
                    'macro_f1':metrics['macro_f1_supported'],'top1':metrics['top1_accuracy'],
                    'epoch':metrics['checkpoint_epoch']})
                runs.append((family,head,seed,directory,cache))
    save_csv(args.output/'validation_summary.csv',validation,list(validation[0]))
    selected={}
    for family in ('frozen672','lora672'):
        grid=[]
        for head in HEADS:
            group=[r for r in validation if r['family']==family and r['head']==head['name']]
            grid.append({'head':head['name'],'tau':head['tau'],
                         'val_macro_f1_mean':mean(r['macro_f1'] for r in group),
                         'val_top1_mean':mean(r['top1'] for r in group)})
        selected[family]=max(grid,key=lambda r:(r['val_macro_f1_mean'],r['val_top1_mean'],-r['tau']))
    atomic_json(args.output/'selected_by_validation.json',selected)
    results={};diagnostics=[];legacy=[]
    for family,head,seed,directory,cache in runs:
        metric=test_head(directory=directory,cache=cache,labels=labels,rows=rows,support=support,device=device)
        results.setdefault((family,head['name']),[]).append(metric)
        from geobaseline.io import read_csv
        diag=tail_diagnostics(metric,read_csv(directory/'test/per_class.csv'))
        for group,values in diag.items():
            diagnostics.append({'family':family,'head':head['name'],'tau':head['tau'],'seed':seed,'cohort':group,**values})
        if family=='frozen672' and head['name']=='linear_ce':
            old=load_json(args.frozen/f'linear_natural/seed_{seed}/test/metrics.json')
            legacy.append({'seed':seed,'top1_change_percentage_points':100*(metric['top1_accuracy']-old['top1_accuracy']),
                           'macro_f1_change_percentage_points':100*(metric['macro_f1_supported']-old['macro_f1_supported'])})
    summary=[]
    for (family,name),values in results.items():
        row=summarize_results(name,values)
        row={'family':family,'head':name,'tau':next(h['tau'] for h in HEADS if h['name']==name),**row}
        summary.append(row)
    save_csv(args.output/'test_mean_std.csv',summary,list(summary[0]))
    save_csv(args.output/'tail_precision_recall.csv',diagnostics,list(diagnostics[0]))
    save_csv(args.output/'frozen_ce_reproduction.csv',legacy,list(legacy[0]))
    comparisons=[]
    fields=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')
    for family in ('frozen672','lora672'):
        control=next(r for r in summary if r['family']==family and r['head']=='linear_ce')
        for row in (r for r in summary if r['family']==family):
            comparisons.append({'family':family,'head':row['head'],'tau':row['tau'],
                                **{field+'_change_pp':100*(row[field+'_mean']-control[field+'_mean']) for field in fields}})
    save_csv(args.output/'comparison_vs_linear_ce.csv',comparisons,list(comparisons[0]))
    from geobaseline.io import read_csv
    prior=[]
    for source,label,variant in [(args.frozen,'Frozen672 linear CE','linear_natural'),
                                (args.lora_suite,'LoRA672 cosine LA 0.5','lora'),
                                (args.adapted,'LoRA672 classwise rerank','lora_classwise_rerank')]:
        item=next(r for r in read_csv(source/'test_mean_std.csv') if r['variant']==variant)
        prior.append({'reference':label,'source':str(source/'test_mean_std.csv'),
                      **{field+'_mean':item[field+'_mean'] for field in fields}})
    save_csv(args.output/'prior_reference_results.csv',prior,list(prior[0]))
    for seed in SEEDS:
        if file_sha256(args.lora_suite/f'lora/seed_{seed}/best.pt')!=checkpoint_sha[str(seed)]:
            raise ValueError('An original LoRA checkpoint was modified')
    verify_cache(frozen_cache,'streetclip',manifest)
    for seed in SEEDS:validate_adapted_source(args.adapted/f'features/seed_{seed}',rows,manifest,seed,checkpoint_sha[str(seed)])
    atomic_json(args.output/'complete.json',{'plan':plan,'training_runs':len(runs),'test_runs':len(runs),
                'selected_by_validation':selected,'results':summary,'inputs_unchanged':True})
    print(json.dumps({'stage':'complete','training_runs':len(runs),'selected_by_validation':selected,'results':summary}),flush=True)


if __name__=='__main__':main()
