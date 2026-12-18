"""OSV-only training from pinned original StreetCLIP; no GeoGuessr checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from geobaseline.io import file_sha256,load_json,read_csv,save_csv
from geobaseline.runtime import seed_everything
from .foundation_backbones import MODELS,download_model,load_encoder
from .foundation_cache import cache_features
from .foundation_train import CountryHead,train_head
from .external_geometry import prepared_image
from .osv_adapt import GLOBAL,LOCAL,bridge,train_global,train_local,build_feature_cache,split_features,predict
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora,restore_adapters,encode_train
from .streetclip_extensions import SEEDS,summarize_results
from .streetclip_linear_la_rerank import separate_output
from .streetclip_lora_xai import relocate
from .streetclip_rerank import evaluate

INITIALIZATION='original-streetclip-pretrained-osv-only'
LORA={'last_blocks':2,'rank':8,'alpha':16}
GLOBAL_CONFIG=dict(GLOBAL,epochs=10,patience=3,lr_lora=2e-5,lr_head=2e-4,prior_count_floor=1)
WARMUP={'epochs':40,'patience':5,'batch_size':512,'lr_linear':.003,'lr_cosine':.003,
        'cosine_scale':25.,'weight_decay':.0001,'deterministic':True,'train_sampling':'shuffle'}
HEAD={'name':'osv_cosine_la05','kind':'cosine','loss':'logit_adjusted','tau':.5}


@torch.no_grad()
def native_features(key,images,model,processor,device):
    if key!='streetclip':raise ValueError('This run requires original StreetCLIP')
    images=[prepared_image(image,ui_masks=False) for image in images]
    return encode_train(images,model,processor,device,(672,294))


def training_rows(records):
    if any(r.get('domain')!='osv' or r['split'] not in ('train','val') for r in records):
        raise ValueError('Only OSV train and validation images are permitted')
    return [dict(row,relative_path='osv_train/'+row['relative_path']) for row in records]


def fresh_lora(model,seed):
    seed_everything(seed+1000,True)
    parameters=attach_lora(model,LORA)
    if not parameters or not all('lora_' in name for name in parameters):
        raise ValueError('Unexpected trainable backbone parameters')
    if any(torch.count_nonzero(p).item() for name,p in parameters.items() if 'lora_b' in name):
        raise ValueError('LoRA must start with an exactly zero residual')
    return {'configuration':LORA,'zero_initialized_residual':True,
            'trainable_parameters':sum(p.numel() for p in parameters.values())}


def fresh_local(dimension,classes,seed,device):
    seed_everything(seed+2000,True)
    return CountryHead(dimension,classes,'cosine',25.).to(device)


def read_protocol(prepared):
    proof=load_json(prepared/'complete.json')
    if proof['split_counts']!={'train':100000,'val':10000,'test':10000} or proof['original_train_replay_images']!=0:
        raise ValueError('Expected the sealed OSV 100k/10k/10k protocol')
    for name,sha in proof['sha256'].items():
        if file_sha256(prepared/name)!=sha:raise ValueError('OSV protocol changed: '+name)
    labels=load_json(prepared/'labels.json')
    if len(labels)!=124:raise ValueError('Keep the agreed 124-output mapping')
    raw=read_csv(prepared/'manifest.csv');rows=training_rows(raw);test=read_csv(prepared/'test.csv')
    if len(rows)!=110000 or len(test)!=10000:raise ValueError('Unexpected manifest sizes')
    countries=read_csv(prepared/'country_counts.csv')
    if [r['label'] for r in countries]!=labels:raise ValueError('Country support order changed')
    support=[{'label':r['label'],'train':int(r['osv_train']),'unique_images':int(r['original_unique_images'])} for r in countries]
    counts=torch.bincount(torch.tensor([int(r['label_id']) for r in rows if r['split']=='train']),minlength=len(labels))
    if counts.tolist()!=[r['train'] for r in support]:raise ValueError('OSV train counts differ from the sealed split')
    return proof,labels,rows,test,support,counts


def run_seed(args,seed):
    seed_everything(seed,True);device=torch.device('cuda')
    proof,labels,rows,test,support,counts=read_protocol(args.prepared)
    directory=args.output/f'seed_{seed}';directory.mkdir(parents=True,exist_ok=True)
    pretrained=download_model('streetclip',args.models_root)
    original=load_json(pretrained/'verified_weights.json')
    from . import osv_adapt,streetclip_adapt,streetclip_views,foundation_cache,foundation_train
    paths=[Path(__file__),Path(osv_adapt.__file__),Path(streetclip_adapt.__file__),Path(streetclip_views.__file__),
           Path(foundation_cache.__file__),Path(foundation_train.__file__)]
    sources={p.name:file_sha256(p) for p in paths}
    spec={'initialization':INITIALIZATION,'pretrained':original,'sources':sources,
          'prepared_sha256':file_sha256(args.prepared/'complete.json'),'seed':seed,
          'geoguessr_checkpoints_loaded':False,'old_train_replay_images':0,'outputs':labels,
          'actual_osv_train_counts':counts.tolist(),'prior_count_floor':1,'lora':LORA,
          'selection':'OSV spatial validation only; test excluded',
          'cohorts':'Original dataset unique-image-count cohorts retained as metadata only'}
    if (directory/'initialization.json').exists() and load_json(directory/'initialization.json')!=spec:
        raise ValueError('Refusing to resume a run with another initialization')
    atomic_json(directory/'initialization.json',spec)
    if (directory/'complete.json').exists():
        done=load_json(directory/'complete.json')
        if done['initialization']!=INITIALIZATION or done['geoguessr_checkpoints_loaded']:
            raise ValueError('Existing results belong to another training origin')
        for name,sha in done['checkpoint_sha256'].items():
            if file_sha256(directory/name)!=sha:raise ValueError('Completed checkpoint changed')
        return
    input_root=args.output/'input_bridge'
    bridge(input_root,{'osv_train':args.images,'osv_test':args.root/'data/external_osv5m_cff33609b56b'},args.root)
    # Cache the SAME unadapted pretrained encoder once and share across seeds.
    native=args.output/'pretrained_features'
    cache_meta=cache_features('streetclip',pretrained,input_root,rows,
        {'manifest_sha256':proof['sha256']['manifest.csv']},native,device,batch_size=8,workers=4,
        view_encoder=native_features,view_spec={'initialization':INITIALIZATION,'width_height':[672,294],
          'footer_redaction':'14/224 before resizing','source_sha256':sources[Path(__file__).name]})
    # A new classifier first learns from OSV features, before LoRA is unfrozen.
    smoothed_support=[dict(row,train=max(1,row['train'])) for row in support]
    warm=directory/'head_warmup'
    train_head(encoder='streetclip',head=HEAD,seed=seed,config=WARMUP,cache=native,
        cache_meta=cache_meta,labels=labels,rows=rows,support=smoothed_support,
        summary={'manifest_sha256':proof['sha256']['manifest.csv']},output=warm,device=device)
    warm_state=torch.load(warm/'best.pt',map_location=device,weights_only=True)
    if warm_state['spec']['cache_fingerprint']!=cache_meta['fingerprint'] or warm_state['spec']['labels']!=labels:
        raise ValueError('Warmup head does not belong to this OSV/pretrained cache')
    head=CountryHead(cache_meta['dimension'],len(labels),'cosine',25.).to(device)
    head.load_state_dict(warm_state['model']);del warm_state
    model,processor=load_encoder('streetclip',pretrained,device)
    adapter_proof=fresh_lora(model,seed)
    atomic_json(directory/'fresh_adapter.json',adapter_proof)
    global_choice=train_global(directory/'global',seed,model,head,processor,input_root,rows,
        labels,support,device,dict(spec,osv_warmup_head_sha256=file_sha256(warm/'best.pt')),config=GLOBAL_CONFIG)
    checkpoint=torch.load(directory/'global/best.pt',map_location=device,weights_only=True)
    if checkpoint['spec']['initialization']!=INITIALIZATION:raise ValueError('Global checkpoint has another origin')
    head.load_state_dict(checkpoint['head']);restore_adapters(model,checkpoint['adapters']);del checkpoint
    model.eval().requires_grad_(False);head.eval().requires_grad_(False)
    cache=directory/'adapted_features'
    meta=build_feature_cache(cache,input_root,rows,model,head,processor,device,
        {'initialization':INITIALIZATION,'sources':sources,'seed':seed,
         'prepared_sha256':spec['prepared_sha256'],'global_sha256':global_choice['checkpoint_sha256']})
    gx,cx,y,_=split_features(cache,rows,'train',device);vx,vc,vy,_=split_features(cache,rows,'val',device)
    with torch.no_grad():base=head(gx);vbase=head(vx)
    local_initial=fresh_local(meta['dimension'],len(labels),seed,device)
    local_choice=train_local(directory/'local',seed,head,local_initial,(cx,y,base),(vc,vy,vbase),labels,support,
        counts.to(device).clamp_min(1),device,{'initialization':INITIALIZATION,'local_head':'new random initialization',
          'seed':seed,'cache_fingerprint':meta['fingerprint'],'global_sha256':global_choice['checkpoint_sha256'],
          'sources':sources,'actual_train_counts':counts.tolist(),'prior_count_floor':1},config=LOCAL)
    state=torch.load(directory/'local/best.pt',map_location=device,weights_only=True)
    if state['spec']['initialization']!=INITIALIZATION:raise ValueError('Local checkpoint has another origin')
    local=CountryHead(meta['dimension'],len(labels)).to(device);local.load_state_dict(state['model'])
    local.eval().requires_grad_(False)
    del gx,cx,y,vx,vc,vy,base,vbase,state,local_initial;torch.cuda.empty_cache()
    atomic_json(directory/'selected_by_validation.json',{'initialization':INITIALIZATION,
        'global':global_choice,'local':local_choice,'test_used_for_selection':False})
    bridged=[dict(row,relative_path='osv_test/'+row['relative_path']) for row in test]
    predictions=predict(directory/'test_predictions',input_root,bridged,model,head,local,processor,
        local_choice['weight'],device,{'initialization':INITIALIZATION,'sources':sources,
        'global_sha256':global_choice['checkpoint_sha256'],'local_sha256':local_choice['checkpoint_sha256'],
        'lambda':local_choice['weight'],'test_manifest_sha256':proof['sha256']['test.csv']})
    targets=torch.tensor([int(row['label_id']) for row in test],device=device)
    for variant in ('global','rerank'):
        ids=torch.tensor([row[variant+'_ids'] for row in predictions],device=device)
        scores=torch.tensor([row[variant+'_scores'] for row in predictions],device=device)
        metric=evaluate(directory/'test'/variant,ids,scores,targets,test,labels,support,proof['sha256']['test.csv'],seed)
        metric.update(initialization=INITIALIZATION,variant=variant,geoguessr_checkpoints_loaded=False,
                      osv_train_images=100000,old_train_replay_images=0)
        atomic_json(directory/'test'/variant/'metrics.json',metric)
    if load_json(pretrained/'verified_weights.json')!=original:raise ValueError('Pretrained provenance changed')
    for name,sha in original['sha256'].items():
        if file_sha256(pretrained/name)!=sha:raise ValueError('Original pretrained file changed')
    atomic_json(directory/'complete.json',{'seed':seed,'initialization':INITIALIZATION,
        'pretrained':original,'geoguessr_checkpoints_loaded':False,'old_train_replay_images':0,
        'split_counts':proof['split_counts'],'global':global_choice,'local':local_choice,
        'checkpoint_sha256':{name:file_sha256(directory/name) for name in ['head_warmup/best.pt','global/best.pt','local/best.pt']}})
    del model,processor,head,local;torch.cuda.empty_cache()


def summarize(output):
    for seed in SEEDS:
        proof=load_json(output/f'seed_{seed}/complete.json')
        if proof['initialization']!=INITIALIZATION or proof['geoguessr_checkpoints_loaded']:
            raise ValueError('All three seeds must start from original pretrained StreetCLIP')
    results=[summarize_results(variant,[load_json(output/f'seed_{seed}/test/{variant}/metrics.json') for seed in SEEDS])
             for variant in ('global','rerank')]
    save_csv(output/'test_mean_std.csv',results,list(results[0]))
    comparisons=[]
    for field in ('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99'):
        before=results[0][field+'_mean'];after=results[1][field+'_mean']
        comparisons.append({'metric':field,'global_mean':before,'rerank_mean':after,
            'change_percentage_points':100*(after-before) if after is not None and before is not None else None})
    save_csv(output/'global_vs_rerank_five_metrics.csv',comparisons,list(comparisons[0]))
    atomic_json(output/'complete.json',{'initialization':INITIALIZATION,'results':results,'seeds':list(SEEDS),
        'geoguessr_checkpoints_loaded':False,'split_counts':{'train':100000,'val':10000,'test':10000},
        'old_train_replay_images':0,'test_used_for_model_selection':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','images','models-root','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--all-seeds',action='store_true')
    args=parser.parse_args();args.root=args.root.resolve()
    for name in ('prepared','images','models_root','output'):
        setattr(args,name,relocate(getattr(args,name),args.root))
    separate_output(args.output,[args.prepared,args.images,args.models_root,Path(__file__).parent])
    if not torch.cuda.is_available():raise ValueError('Request a MIG 35GB GPU')
    if args.all_seeds and args.seed is not None:raise ValueError('Choose all-seeds or one seed')
    if not args.all_seeds and args.seed is None:raise ValueError('Choose a seed')
    args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    if args.all_seeds:
        for seed in SEEDS:run_seed(args,seed)
        summarize(args.output)
    else:run_seed(args,args.seed)


if __name__=='__main__':main()
