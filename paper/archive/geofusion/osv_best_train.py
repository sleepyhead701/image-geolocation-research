"""Transfer GeoGuessr's xai_dense settings, never its weights, to OSV-only data."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from geobaseline.io import file_sha256,load_json,save_csv
from geobaseline.runtime import seed_everything
from geobaseline.train import save_checkpoint
from .cache import canonical_hash
from .foundation_backbones import download_model,load_encoder
from .foundation_cache import cache_features
from .foundation_train import CountryHead,train_head
from .osv_adapt import bridge,train_global,build_feature_cache,split_features
from .osv_best_cache import build_dense_cache,split_dense
from .osv_best_views import SIZE,VIEW_SPEC,native_features,encode_scene,encode_tiles,dense_features
from .osv_pretrained_train import INITIALIZATION,LORA,fresh_lora,read_protocol
from .residual_cache import atomic_json
from .streetclip_adapt import restore_adapters
from .streetclip_extensions import SEEDS,summarize_results
from .streetclip_linear_la_rerank import separate_output
from .streetclip_lora_rerank import fit_reranker,CONFIG as LOCAL_CONFIG
from .streetclip_rerank import evaluate,local_scores,rerank,rank_report
from .streetclip_xai_rerank import lock_candidates

VARIANTS=('global','e2_rerank','uniform_dense','xai_dense')
PRIMARY='xai_dense'
WARMUP={'epochs':100,'patience':101,'batch_size':512,'image_batch_size':8,'num_workers':4,
 'lr_linear':.003,'lr_cosine':.001,'weight_decay':.0001,'cosine_scale':25.,
 'deterministic':True,'train_sampling':'shuffle'}
GLOBAL={'epochs':6,'patience':7,'micro_batch':8,'effective_batch':32,'workers':4,
 'lr_head':1e-4,'lr_lora':1e-4,'tau':.5,'checkpoint_steps':100,'prior_count_floor':1}
HEAD={'name':'osv_best_cosine_la05','kind':'cosine','loss':'logit_adjusted','tau':.5}


def validate_disjoint(rows,test,expected=None):
    expected=expected or {'train':100000,'val':10000,'test':10000}
    grouped={split:[r for r in rows if r['split']==split] for split in ('train','val')}
    grouped['test']=test;identifiers={}
    for split,records in grouped.items():
        paths=[r['relative_path'] for r in records]
        if any(Path(p).is_absolute() or '..' in Path(p).parts for p in paths):raise ValueError('Unsafe OSV image path')
        ids={Path(p).name for p in paths}
        if len(records)!=expected[split] or len(ids)!=len(records):raise ValueError('OSV split size or image uniqueness differs')
        identifiers[split]=ids
    if (identifiers['train']&identifiers['val'] or identifiers['train']&identifiers['test']
            or identifiers['val']&identifiers['test']):raise ValueError('An OSV image crosses train/validation/test')


def own_checkpoint(path,output,device='cpu'):
    path=Path(path).resolve()
    if not path.is_relative_to(Path(output).resolve()):
        raise ValueError('Only newly trained OSV checkpoints in this run may be loaded')
    return torch.load(path,map_location=device,weights_only=True)


def source_proof():
    names=('osv_best_train.py','osv_best_views.py','osv_best_cache.py','osv_adapt.py',
        'osv_pretrained_train.py','foundation_train.py','foundation_cache.py',
        'foundation_backbones.py','streetclip_xai_regions.py','streetclip_xai_rerank.py',
        'streetclip_lora_rerank.py','streetclip_adapt.py','streetclip_views.py','external_geometry.py')
    return {name:file_sha256(Path(__file__).with_name(name)) for name in names}


def gpu_preflight(args,plan,labels,rows):
    marker=args.output/'gpu_preflight.json'
    if marker.exists():
        if load_json(marker)['plan_sha256']!=canonical_hash(plan):raise ValueError('GPU preflight belongs to another plan')
        return
    from .osv_adapt import MixedImages
    native=download_model('streetclip',args.models_root);device=torch.device('cuda')
    model,processor=load_encoder('streetclip',native,device)
    selected=[r for r in rows if r['split']=='train'][:2]
    data=MixedImages(args.output/'input_bridge',selected);images=[data[i][0] for i in range(len(selected))]
    with torch.no_grad():before=encode_scene(images,model,processor,device)
    fresh_lora(model,406);head=CountryHead(768,len(labels)).to(device)
    with torch.no_grad():unchanged=encode_scene(images,model,processor,device)
    torch.testing.assert_close(before,unchanged,rtol=0,atol=0)
    actual=encode_scene(images,model,processor,device)
    target=torch.tensor([int(r['label_id']) for r in selected],device=device)
    (torch.nn.functional.cross_entropy(head(actual),target)*1024).backward()
    grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(bool(g.abs().sum()>0) for g in grads):
        raise ValueError('OSV LoRA GPU backward preflight failed')
    model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False);head.eval().requires_grad_(False)
    features=dense_features(images,model,processor,head,device,before)
    crops=encode_tiles(images,model,processor,device)
    if crops.shape!=(2,4,768) or not torch.isfinite(crops).all():raise ValueError('OSV crop GPU preflight failed')
    atomic_json(marker,{'plan_sha256':canonical_hash(plan),'gpu':torch.cuda.get_device_name(),
        'zero_lora_forward_equal':True,'finite_nonzero_lora_gradients':True,
        'xai_forward_equal':True,'dense_shapes':{name:list(value.shape) for name,value in features.items()},
        'geoguessr_checkpoints_loaded':False,'geoguessr_ui_masks':False,'test_images_used':0})
    del model,processor,head,actual,before,unchanged,features,crops,grads
    torch.cuda.empty_cache()


def load_trained(args,seed,labels,device):
    native=download_model('streetclip',args.models_root)
    model,processor=load_encoder('streetclip',native,device)
    fresh_lora(model,seed)
    state=own_checkpoint(args.output/f'seed_{seed}/global/best.pt',args.output,device)
    if state['spec']['initialization']!=INITIALIZATION or state['spec']['geoguessr_checkpoints_loaded']:
        raise ValueError('Global checkpoint has a foreign initialization')
    restore_adapters(model,state['adapters'])
    head=CountryHead(768,len(labels)).to(device);head.load_state_dict(state['head'])
    return model.eval().requires_grad_(False),processor,head.eval().requires_grad_(False)


def load_head(path,args,labels,device):
    state=own_checkpoint(path,args.output,device)
    head=CountryHead(state['model']['linear.weight'].shape[1],len(labels)).to(device)
    head.load_state_dict(state['model'])
    return head.eval().requires_grad_(False)


def train_seed(args,seed,plan,labels,rows,support):
    device=torch.device('cuda');directory=args.output/f'seed_{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    sealed=directory/'selected_before_test.json'
    if sealed.exists():
        selection=load_json(sealed)
        if selection['plan_sha256']!=canonical_hash(plan):raise ValueError('Seed selection belongs to a different plan')
        for name,sha in selection['checkpoint_sha256'].items():
            if file_sha256(directory/name)!=sha:raise ValueError('Sealed OSV checkpoint changed')
        return selection
    seed_everything(seed,True)
    native=download_model('streetclip',args.models_root);weights=load_json(native/'verified_weights.json')
    cached=args.output/'pretrained_features'
    meta=cache_features('streetclip',native,args.output/'input_bridge',rows,
        {'manifest_sha256':plan['osv_manifest_sha256']},cached,device,batch_size=8,workers=4,
        view_encoder=native_features,view_spec={'views':VIEW_SPEC,'sources':plan['sources']})
    floor_support=[dict(r,train=max(1,int(r['train']))) for r in support]
    warm=directory/'head_warmup'
    train_head(encoder='streetclip',head=HEAD,seed=seed,config=WARMUP,cache=cached,
        cache_meta=meta,labels=labels,rows=rows,support=floor_support,
        summary={'manifest_sha256':plan['osv_manifest_sha256']},output=warm,device=device)
    state=own_checkpoint(warm/'best.pt',args.output,device)
    head=CountryHead(meta['dimension'],len(labels)).to(device);head.load_state_dict(state['model']);del state
    model,processor=load_encoder('streetclip',native,device);adapter=fresh_lora(model,seed)
    atomic_json(directory/'fresh_initialization.json',{'initialization':INITIALIZATION,
        'native_weights':weights,'adapter':adapter,'geoguessr_checkpoints_loaded':False})
    provenance={'initialization':INITIALIZATION,'geoguessr_checkpoints_loaded':False,
        'plan_sha256':canonical_hash(plan),'native_weights':weights,'views':VIEW_SPEC,
        'osv_warmup_head_sha256':file_sha256(warm/'best.pt'),'lora':LORA,'labels':labels}
    global_choice=train_global(directory/'global',seed,model,head,processor,args.output/'input_bridge',
        rows,labels,support,device,provenance,config=GLOBAL,encode_fn=encode_scene)
    state=own_checkpoint(directory/'global/best.pt',args.output,device)
    head.load_state_dict(state['head']);restore_adapters(model,state['adapters']);del state
    model.eval().requires_grad_(False);head.eval().requires_grad_(False)
    cache=directory/'features_trainval'
    global_meta=build_feature_cache(cache,args.output/'input_bridge',rows,model,head,processor,device,
        {'seed':seed,'plan_sha256':canonical_hash(plan),'global_sha256':global_choice['checkpoint_sha256'],
         'views':VIEW_SPEC,'test_images':0},encode_fn=encode_scene,crop_fn=encode_tiles)
    gx,cx,y,_=split_features(cache,rows,'train',device)
    vx,vc,vy,_=split_features(cache,rows,'val',device)
    with torch.no_grad():base=head(gx);vbase=head(vx)
    local_choice=fit_reranker(directory/'local',seed,(cx,y,base),(vc,vy,vbase),labels,floor_support,
        device,dict(provenance,global_sha256=global_choice['checkpoint_sha256'],cache=global_meta['fingerprint']),config=LOCAL_CONFIG)
    local=load_head(directory/'local/best.pt',args,labels,device)
    with torch.no_grad():
        full=base+local_choice['weight']*local_scores(local,cx,'classwise')
        vfull=vbase+local_choice['weight']*local_scores(local,vc,'classwise')
        locked=lock_candidates(vfull,vbase)
    del gx,cx,vx,vc
    dense=directory/'dense_trainval'
    dense_meta=build_dense_cache(dense,args.output/'input_bridge',rows,model,head,processor,device,
        {'seed':seed,'plan_sha256':canonical_hash(plan),'global_sha256':global_choice['checkpoint_sha256'],
         'base_cache':global_meta['fingerprint'],'ground_truth_used_for_attribution':False,'views':VIEW_SPEC},
        np.load(cache/'global.npy',mmap_mode='r'))
    choices={}
    for variant in ('uniform_dense','xai_dense'):
        x=split_dense(dense,variant,rows,'train',device)
        v=split_dense(dense,variant,rows,'val',device)
        choices[variant]=fit_reranker(directory/'aux'/variant,seed,(x,y,full),(v,vy,locked),
            labels,floor_support,device,dict(provenance,variant=variant,
            dense_cache=dense_meta['fingerprint'],local_checkpoint_sha256=local_choice['checkpoint_sha256']),config=LOCAL_CONFIG)
        del x,v
    paths=['head_warmup/best.pt','global/best.pt','local/best.pt',
        'aux/uniform_dense/best.pt','aux/xai_dense/best.pt']
    selection={'seed':seed,'plan_sha256':canonical_hash(plan),'initialization':INITIALIZATION,
        'global':global_choice,'local':local_choice,'aux':choices,'primary_variant_fixed_before_osv_test':PRIMARY,
        'test_used_for_selection':False,'test_features_extracted':False,
        'checkpoint_sha256':{name:file_sha256(directory/name) for name in paths}}
    atomic_json(sealed,selection)
    del model,head,processor,local,y,vy,base,vbase,full,vfull,locked
    torch.cuda.empty_cache();return selection


def variant_rankings(global_logits,crops,local,local_choice,dense,aux_heads,aux_choices):
    global_ids,global_scores=rerank(global_logits,None,0.)
    full=global_logits+local_choice['weight']*local_scores(local,crops,'classwise')
    locked=lock_candidates(full,global_logits)
    result={'global':(global_ids,global_scores),'e2_rerank':rerank(locked,None,0.)}
    for name in ('uniform_dense','xai_dense'):
        result[name]=rerank(locked,local_scores(aux_heads[name],dense[name],'classwise'),aux_choices[name]['weight'])
    for name,(ids,_) in result.items():
        if not torch.equal(ids.sort(1).values,global_ids.sort(1).values):
            raise ValueError('OSV '+name+' changed the fixed global Top-5 candidates')
    return result


def evaluate_seed(args,seed,plan,labels,test,support):
    device=torch.device('cuda');directory=args.output/f'seed_{seed}'
    if (directory/'complete.json').exists():
        done=load_json(directory/'complete.json')
        if done['plan_sha256']!=canonical_hash(plan):raise ValueError('Completed seed has a different plan')
        for name,sha in done['file_sha256'].items():
            if file_sha256(directory/name)!=sha:raise ValueError('Completed OSV result changed')
        return
    selection=load_json(directory/'selected_before_test.json')
    model,processor,head=load_trained(args,seed,labels,device)
    local=load_head(directory/'local/best.pt',args,labels,device)
    aux_heads={name:load_head(directory/'aux'/name/'best.pt',args,labels,device)
        for name in ('uniform_dense','xai_dense')}
    rows=[dict(r,relative_path='osv_test/'+r['relative_path'],split='test') for r in test]
    cache=directory/'features_test'
    meta=build_feature_cache(cache,args.output/'input_bridge',rows,model,head,processor,device,
        {'seed':seed,'plan_sha256':canonical_hash(plan),'selection_sha256':file_sha256(directory/'selected_before_test.json'),
         'osv_test_sha256':plan['osv_test_sha256'],'views':VIEW_SPEC},encode_fn=encode_scene,crop_fn=encode_tiles)
    dense_cache=directory/'dense_test'
    build_dense_cache(dense_cache,args.output/'input_bridge',rows,model,head,processor,device,
        {'seed':seed,'plan_sha256':canonical_hash(plan),'test_cache':meta['fingerprint'],'views':VIEW_SPEC,
         'selection_sha256':file_sha256(directory/'selected_before_test.json'),'ground_truth_used_for_attribution':False},
        np.load(cache/'global.npy',mmap_mode='r'))
    del model,processor;torch.cuda.empty_cache()
    gx,cx,y,records=split_features(cache,rows,'test',device)
    values={name:split_dense(dense_cache,name,rows,'test',device) for name in ('uniform_dense','xai_dense')}
    with torch.no_grad():
        logits=head(gx)
        rankings=variant_rankings(logits,cx,local,selection['local'],values,aux_heads,selection['aux'])
    results={}
    for name,(ids,scores) in rankings.items():
        metric=evaluate(directory/'test'/name,ids,scores,y,records,labels,support,plan['osv_test_sha256'],seed)
        metric.update(initialization=INITIALIZATION,geoguessr_checkpoints_loaded=False,
            osv_train_images=100000,variant=name,primary_variant=PRIMARY,
            footer_redacted=True,geoguessr_ui_masks=False,
            cohort_definition='Groups 1-19/20-99 use original GeoGuessr class counts as metadata, not OSV rarity')
        atomic_json(directory/'test'/name/'metrics.json',metric);results[name]=metric
    global_state=own_checkpoint(directory/'global/best.pt',args.output)
    bundle={'initialization':INITIALIZATION,'native_weights':plan['native_weights'],'labels':labels,
        'seed':seed,'lora':LORA,'size':list(SIZE),'views':VIEW_SPEC,'adapters':global_state['adapters'],
        'global_head':global_state['head'],'local_head':local.state_dict(),
        'dense_heads':{name:head_.state_dict() for name,head_ in aux_heads.items()},
        'local_lambda':selection['local']['weight'],
        'dense_lambdas':{name:selection['aux'][name]['weight'] for name in ('uniform_dense','xai_dense')},
        'primary_variant':PRIMARY,'plan_sha256':canonical_hash(plan)}
    save_checkpoint(directory/'inference.pt',bundle)
    paths=['inference.pt',*[f'test/{name}/metrics.json' for name in VARIANTS]]
    atomic_json(directory/'complete.json',{'seed':seed,'plan_sha256':canonical_hash(plan),
        'initialization':INITIALIZATION,'geoguessr_checkpoints_loaded':False,'results':results,
        'test_images':10000,'file_sha256':{name:file_sha256(directory/name) for name in paths}})
    del head,local,aux_heads,gx,cx,y,values,logits,rankings,bundle,global_state
    torch.cuda.empty_cache()


def summarize(output,plan,reference):
    results=[summarize_results(name,[load_json(output/f'seed_{s}/test/{name}/metrics.json') for s in SEEDS])
        for name in VARIANTS]
    fields=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')
    comparison=[]
    for record in results:
        for field in fields:
            comparison.append({'variant':record['variant'],'metric':field,'mean':record[field+'_mean'],
                'std':record[field+'_std'],'change_vs_new_e2_percentage_points':100*(record[field+'_mean']-results[1][field+'_mean'])})
    save_csv(output/'test_mean_std.csv',results,list(results[0]))
    save_csv(output/'comparison_five_metrics.csv',comparison,list(comparison[0]))
    reference_marker=load_json(reference/'complete.json')
    if (reference_marker['initialization']!=INITIALIZATION or reference_marker['geoguessr_checkpoints_loaded']
            or reference_marker['split_counts']!=plan['split_counts']):
        raise ValueError('The previous comparison must be the same OSV/native-only protocol')
    old=next(r for r in reference_marker['results'] if r['variant']=='rerank')
    deltas=[{'metric':f,'old_osv_rerank_mean':old[f+'_mean'],
        'new_xai_dense_mean':results[-1][f+'_mean'],
        'change_percentage_points':100*(results[-1][f+'_mean']-old[f+'_mean'])} for f in fields]
    save_csv(output/'vs_previous_osv_6417.csv',deltas,list(deltas[0]))
    atomic_json(output/'complete.json',{'initialization':INITIALIZATION,'plan':plan,'results':results,
        'primary_variant':PRIMARY,'seeds':list(SEEDS),'test_images':10000,
        'geoguessr_checkpoints_loaded':False,'all_variants_preserve_global_top5':True,
        'reference_metrics_only':str(reference/'complete.json'),
        'interpretation':'Old-vs-new changes include UI-mask correction, training schedule and dense branch. Use the new e2/uniform controls to isolate XAI.'})
    print(json.dumps({'stage':'complete','results':results}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','images','models-root','output','reference-output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.root=a.root.resolve()
    for name in ('prepared','images','models_root','output','reference_output'):
        value=getattr(a,name).resolve()
        if not value.is_relative_to(a.root):raise ValueError('Path leaves the authorized workspace')
        setattr(a,name,value)
    separate_output(a.output,[a.prepared,a.images,a.models_root,a.reference_output,Path(__file__).parent])
    if not torch.cuda.is_available():raise ValueError('Request one Slurm MIG 35GB GPU')
    torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=True)
    proof,labels,rows,test,support,_=read_protocol(a.prepared)
    validate_disjoint(rows,test)
    reference_initialization=load_json(a.reference_output/'seed_406/initialization.json')
    if (reference_initialization['prepared_sha256']!=file_sha256(a.prepared/'complete.json')
            or reference_initialization['geoguessr_checkpoints_loaded']):
        raise ValueError('The previous OSV reference used a different split or training origin')
    native=download_model('streetclip',a.models_root)
    plan={'initialization':INITIALIZATION,'native_weights':load_json(native/'verified_weights.json'),
        'split_counts':proof['split_counts'],'osv_prepared_sha256':file_sha256(a.prepared/'complete.json'),
        'osv_manifest_sha256':proof['sha256']['manifest.csv'],'osv_test_sha256':proof['sha256']['test.csv'],
        'sources':source_proof(),'views':VIEW_SPEC,'warmup':WARMUP,'global_training':GLOBAL,'local_training':LOCAL_CONFIG,
        'lora':LORA,'head':HEAD,'seeds':list(SEEDS),'primary_variant':PRIMARY,'variants':list(VARIANTS),
        'geoguessr_checkpoints_loaded':False,'geoguessr_images_used':0,
        'transfer':'Configuration of xai_dense from GeoGuessr job65755; no learned weights or old attribution maps',
        'selection':'Every epoch/lambda uses only OSV spatial validation; all seeds sealed before test inference'}
    if (a.output/'plan.json').exists() and load_json(a.output/'plan.json')!=plan:
        raise ValueError('OSV best-settings resume plan changed')
    atomic_json(a.output/'plan.json',plan)
    bridge(a.output/'input_bridge',{'osv_train':a.images,
        'osv_test':a.root/'data/external_osv5m_cff33609b56b'},a.root)
    gpu_preflight(a,plan,labels,rows)
    for seed in SEEDS:train_seed(a,seed,plan,labels,rows,support)
    atomic_json(a.output/'all_selections_sealed_before_test.json',{'plan_sha256':canonical_hash(plan),
        'seeds':list(SEEDS),'selection_sha256':{str(s):file_sha256(a.output/f'seed_{s}/selected_before_test.json') for s in SEEDS}})
    for seed in SEEDS:evaluate_seed(a,seed,plan,labels,test,support)
    summarize(a.output,plan,a.reference_output)


if __name__=='__main__':main()
