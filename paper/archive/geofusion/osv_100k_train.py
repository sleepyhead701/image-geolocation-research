"""OSV-only 100k adaptation and matched frozen-baseline evaluation on 10k test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from geobaseline.io import file_sha256,load_json,load_prepared,read_csv,save_csv
from geobaseline.runtime import seed_everything
from .cache import canonical_hash
from .foundation_backbones import download_model,load_encoder
from .foundation_train import CountryHead
from .osv_adapt import GLOBAL,LOCAL,bridge,train_global,train_local,build_feature_cache,split_features,predict
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora,restore_adapters
from .streetclip_extensions import SEEDS,summarize_results
from .streetclip_linear_la_rerank import separate_output
from .streetclip_lora_rerank import encoder_preflight
from .streetclip_lora_xai import relocate
from .streetclip_rerank import evaluate
from .streetclip_xai_rerank import load_heads,verify_sources

TRAIN_CONFIG=dict(GLOBAL,epochs=10,patience=3,lr_lora=2e-5,lr_head=2e-4,prior_count_floor=1)
LOCAL_CONFIG=dict(LOCAL,epochs=40)
FIELDS=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')


def only_osv_rows(records):
    if any(r['domain']!='osv' or r['split'] not in ('train','val') for r in records):
        raise ValueError('Only OSV training/validation rows are allowed')
    return [dict(r,relative_path='osv_train/'+r['relative_path']) for r in records]


def baseline_subset(journal,rows):
    """Replay frozen 66808 predictions on an independently sealed test subset."""
    wanted={r['relative_path'] for r in rows}
    if len(wanted)!=len(rows):raise ValueError('Duplicate test path')
    result={}
    with journal.open(encoding='utf8') as handle:
        for line in handle:
            record=json.loads(line)
            path=record['relative_path']
            if path in wanted:
                if path in result:raise ValueError('Repeated baseline test prediction')
                if sorted(record['global_ids'])!=sorted(record['rerank_ids']):
                    raise ValueError('Frozen reference changed its Top5 pool')
                result[path]=record
    if set(result)!=wanted:raise ValueError('Frozen baseline lacks selected test images')
    return [result[r['relative_path']] for r in rows]


def summarize(output):
    variants=('baseline_global','baseline_rerank','adapted_global','adapted_rerank')
    rows=[]
    for seed in SEEDS:
        proof=load_json(output/f'seed_{seed}/complete.json')
        if proof['osv_train_images']!=100000 or proof['test_images']!=10000 or proof['old_train_replay_images']!=0:
            raise ValueError('Seed task has another sampling protocol')
    for variant in variants:
        rows.append(summarize_results(variant,[load_json(output/f'seed_{seed}/test/{variant}/metrics.json') for seed in SEEDS]))
    save_csv(output/'test_mean_std.csv',rows,list(rows[0]))
    lookup={r['variant']:r for r in rows};comparisons=[]
    for a,b in [('adapted_rerank','baseline_rerank'),('adapted_global','baseline_global'),('adapted_rerank','adapted_global')]:
        for field in FIELDS:
            after=lookup[a][field+'_mean'];before=lookup[b][field+'_mean']
            comparisons.append({'candidate':a,'reference':b,'metric':field,'candidate_mean':after,
                'reference_mean':before,'change_percentage_points':100*(after-before) if after is not None and before is not None else None})
    save_csv(output/'comparison_five_metrics.csv',comparisons,list(comparisons[0]))
    atomic_json(output/'complete.json',{'results':rows,'comparison':comparisons,'seeds':list(SEEDS),
        'osv_train_images':100000,'validation_images':10000,'test_images':10000,
        'old_train_replay_images':0,'test_used_for_model_selection':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','images','old-prepared','suite','adapted','models-root','baseline-external','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--aggregate',action='store_true')
    args=parser.parse_args();args.root=args.root.resolve()
    for name in ('prepared','images','old_prepared','suite','adapted','models_root','baseline_external','output'):
        setattr(args,name,relocate(getattr(args,name),args.root))
    separate_output(args.output,[args.prepared,args.images,args.old_prepared,args.suite,args.adapted,
                                 args.models_root,args.baseline_external,Path(__file__).parent])
    args.output.mkdir(parents=True,exist_ok=True)
    if args.aggregate:summarize(args.output);return
    if args.seed is None or not torch.cuda.is_available():raise ValueError('Choose a seed and request MIG 35GB')
    seed=args.seed;seed_everything(seed,True);torch.set_num_threads(2);device=torch.device('cuda')
    labels,old_rows,support,old=load_prepared(args.old_prepared)
    proof=verify_sources(args.adapted,args.suite,labels,old_rows,old)
    preparation=load_json(args.prepared/'complete.json')
    if preparation['split_counts']!={'train':100000,'val':10000,'test':10000} or preparation['original_train_replay_images']!=0:
        raise ValueError('Expected exactly 100k OSV train, 10k val, 10k test')
    if load_json(args.prepared/'labels.json')!=labels:raise ValueError('Output label order changed')
    for name,sha in preparation['sha256'].items():
        if file_sha256(args.prepared/name)!=sha:raise ValueError('Sealed split file changed: '+name)
    source_rows=read_csv(args.prepared/'manifest.csv');rows=only_osv_rows(source_rows)
    test=read_csv(args.prepared/'test.csv')
    counts=torch.bincount(torch.tensor([int(r['label_id']) for r in rows if r['split']=='train']),minlength=len(labels))
    osv_support=[dict(row,train=int(counts[i])) for i,row in enumerate(support)]
    directory=args.output/f'seed_{seed}';directory.mkdir(parents=True,exist_ok=True)
    input_root=directory/'input_bridge'
    bridge(input_root,{'osv_train':args.images,'osv_test':args.root/'data/external_osv5m_cff33609b56b'},args.root)
    from . import osv_adapt,streetclip_views,osv_100k_data
    sources={p.name:file_sha256(p) for p in [Path(__file__),Path(osv_adapt.__file__),Path(streetclip_views.__file__),Path(osv_100k_data.__file__)]}
    spec={'prepared_sha256':file_sha256(args.prepared/'complete.json'),'sources':sources,
          'initial_model':proof[str(seed)],'old_train_replay_images':0,'outputs':labels,
          'train_count_per_label':counts.tolist(),'prior_count_floor':1,
          'selection':'Only 10k OSV spatial validation; test excluded','test_sampling':'Country-balanced 10k official test',
          'cohorts':'Original dataset unique-image-count groups, unchanged from earlier runs'}
    head,old_local,initial,_=load_heads(args.suite,args.adapted,seed,labels,device)
    head.requires_grad_(True)
    pretrained=download_model('streetclip',args.models_root);model,processor=load_encoder('streetclip',pretrained,device)
    attach_lora(model,initial['spec']['config']);restore_adapters(model,initial['adapters'])
    replay=encoder_preflight(model,processor,head,old_rows,args.root/'data/compressed_dataset',device,labels,
                            args.suite/f'lora/seed_{seed}/validation/predictions.csv')
    atomic_json(directory/'initial_encoder_replay.json',replay)
    chosen=train_global(directory/'global',seed,model,head,processor,input_root,rows,labels,osv_support,device,spec,config=TRAIN_CONFIG)
    checkpoint=torch.load(directory/'global/best.pt',map_location=device,weights_only=True)
    head.load_state_dict(checkpoint['head']);restore_adapters(model,checkpoint['adapters']);del checkpoint,initial
    model.eval().requires_grad_(False);head.eval().requires_grad_(False)
    cache=directory/'adapted_features'
    meta=build_feature_cache(cache,input_root,rows,model,head,processor,device,
          {'sources':sources,'prepared_sha256':spec['prepared_sha256'],'global_checkpoint_sha256':chosen['checkpoint_sha256'],'seed':seed})
    gx,cx,y,_=split_features(cache,rows,'train',device);vx,vc,vy,_=split_features(cache,rows,'val',device)
    with torch.no_grad():base=head(gx);vbase=head(vx)
    local_choice=train_local(directory/'local',seed,head,old_local,(cx,y,base),(vc,vy,vbase),labels,osv_support,
        counts.to(device).clamp_min(1),device,{'sources':sources,'cache':meta['fingerprint'],
          'initial_local_sha256':proof[str(seed)]['local_sha256'],'actual_train_counts':counts.tolist(),'prior_count_floor':1},config=LOCAL_CONFIG)
    state=torch.load(directory/'local/best.pt',map_location=device,weights_only=True)
    local=CountryHead(meta['dimension'],len(labels)).to(device);local.load_state_dict(state['model']);local.eval().requires_grad_(False)
    del gx,cx,y,vx,vc,vy,base,vbase,state;torch.cuda.empty_cache()
    atomic_json(directory/'selected_by_validation.json',{'global':chosen,'local':local_choice,'tests_used':False})
    # Metrics for the baseline and adapted model are computed after selection.
    baseline=load_json(args.baseline_external/'complete.json')
    if baseline['plan']['model_inputs']!=proof or baseline['trained_any_parameters']:
        raise ValueError('Frozen baseline has another initialization')
    journal=args.baseline_external/f'seed_{seed}/predictions.jsonl'
    original_predictions=baseline_subset(journal,test)
    journal_sha=file_sha256(journal)
    bridged_test=[dict(r,relative_path='osv_test/'+r['relative_path']) for r in test]
    predictions=predict(directory/'test_predictions',input_root,bridged_test,model,head,local,processor,
        local_choice['weight'],device,{'source':sources,'global_sha256':chosen['checkpoint_sha256'],
        'local_sha256':local_choice['checkpoint_sha256'],'lambda':local_choice['weight'],
        'test_manifest_sha256':preparation['sha256']['test.csv']})
    targets=torch.tensor([int(r['label_id']) for r in test],device=device)
    for family,records in [('baseline',original_predictions),('adapted',predictions)]:
        for kind in ('global','rerank'):
            ids=torch.tensor([r[kind+'_ids'] for r in records],device=device)
            scores=torch.tensor([r[kind+'_scores'] for r in records],device=device)
            variant=family+'_'+kind
            metric=evaluate(directory/'test'/variant,ids,scores,targets,test,labels,
                osv_support if family=='adapted' else support,preparation['sha256']['test.csv'],seed)
            metric.update(variant=variant,osv_train_images=100000 if family=='adapted' else 0,
                old_train_replay_images=0,baseline_journal_sha256=journal_sha,
                test_labels_without_osv_train=preparation['test_labels_without_osv_train'])
            atomic_json(directory/'test'/variant/'metrics.json',metric)
    if verify_sources(args.adapted,args.suite,labels,old_rows,old)!=proof:raise ValueError('An original source changed')
    atomic_json(directory/'complete.json',{'seed':seed,'global':chosen,'local':local_choice,
        'osv_train_images':100000,'test_images':10000,'validation_images':10000,'old_train_replay_images':0,
        'initial_inputs_unchanged':True,'trained_only_on_osv':True})


if __name__=='__main__':main()
