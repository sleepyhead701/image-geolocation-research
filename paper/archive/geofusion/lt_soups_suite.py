"""StreetCLIP LoRA LT-Soups: independently train, merge, retrain, then evaluate.

All subset members start at the pinned pretrained vision weights. Test labels
are read only after every seed's global/local classifier and lambda are sealed.
The existing Release and all existing baseline source files are read-only inputs.
"""
import argparse
from collections import Counter
from pathlib import Path
import platform
from importlib.metadata import version as package_version

import numpy as np
import torch

from geobaseline.io import file_sha256,load_json,save_csv
from geobaseline.runtime import seed_everything
from .cache import canonical_hash
from .foundation_backbones import download_model,load_encoder
from .foundation_cache import RawImages
from .foundation_train import CountryHead
from .geobench_train import verify_frozen_cache,verify_split,MANIFEST,COUNTS
from .lt_soups_math import average_states,recursive_average,lora_deltas,apply_deltas,atomic_checkpoint
from .lt_soups_train import fit_classifier,fit_member,extract_validation,cpu_state
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora,encode_train,adapted_state
from .streetclip_crop_experiments import verify_sources
from .streetclip_extensions import summarize_results
from .streetclip_linear_la_rerank import FIELDS,separate_output
from .streetclip_lora_rerank import build_cache,split_cache,fit_reranker
from .streetclip_rerank import evaluate,local_scores,rerank


VERSION='streetclip-lora-ltsoups-geolocation-v1'


def validate_subsets(directory,rows,labels,config,frozen_sha):
    marker=load_json(directory/'complete.json')
    train=[r for r in rows if r['split']=='train']
    counts=Counter(int(r['label_id']) for r in train)
    spec=marker['spec']
    if (spec['provenance']['manifest_sha256']!=MANIFEST
            or spec['provenance']['frozen_features_sha256']!=frozen_sha
            or spec['caps']!=config['caps'] or spec['members_per_cap']!=config['members_per_cap']
            or spec['sampling']!=config['sampling'] or spec['sampling_seed']!=config['sampling_seed']
            or spec['kmeans']!=config['kmeans']
            or spec['train_paths_sha256']!=canonical_hash([r['relative_path'] for r in train])
            or spec['train_image_sha256']!=canonical_hash([r['sha256'] for r in train])):
        raise ValueError('Subset inputs differ from the pinned train-only source')
    expected={(cap,branch) for cap in config['caps'] for branch in range(config['members_per_cap'])}
    if {(s['cap'],s['branch']) for s in marker['subsets']}!=expected or len(marker['subsets'])!=len(expected):
        raise ValueError('Incomplete progressive subset collection')
    for entry in marker['subsets']:
        path=directory/entry['file']
        if not path.resolve().is_relative_to(directory.resolve()) or file_sha256(path)!=entry['sha256']:
            raise ValueError('Subset bytes changed')
        subset=load_json(path);ids=subset['train_indices'];cap=entry['cap']
        if len(ids)!=len(set(ids)) or not ids or min(ids)<0 or max(ids)>=len(train):
            raise ValueError('Invalid train-only subset indices')
        if subset['relative_paths']!=[train[i]['relative_path'] for i in ids]:
            raise ValueError('Subset refers to another split or image order')
        actual=Counter(int(train[i]['label_id']) for i in ids)
        budget=[min(cap,counts[i]) for i in range(len(labels))]
        if subset['class_counts']!=budget or [actual[i] for i in range(len(labels))]!=budget:
            raise ValueError('Subset drops a class or changes its budget')
    return marker


def source_hashes():
    from . import (lt_soups_math,lt_soups_train,lt_soups_sampling,streetclip_adapt,
        streetclip_views,streetclip_lora_rerank,streetclip_rerank,foundation_train)
    from geobaseline import preprocessing,metrics
    modules=(lt_soups_math,lt_soups_train,lt_soups_sampling,streetclip_adapt,streetclip_views,
             streetclip_lora_rerank,streetclip_rerank,foundation_train,preprocessing,metrics)
    paths=[Path(__file__),*(Path(m.__file__) for m in modules)]
    return {p.name:file_sha256(p) for p in paths}


def validate_config(config):
    if (config['seeds']!=[406,407,408] or config['caps']!=sorted(set(config['caps']))
            or any(c<1 for c in config['caps']) or config['members_per_cap']<1
            or config['primary_metric']!='macro_f1_supported' or config['test_selection']
            or config['global_size']!=[672,294] or config['crop_size']!=336 or config['cosine_scale']!=25.
            or config['sampling'] not in ('kmeans','random')
            or not all(0<value<1 for value in config['merge']['old_weights'])):
        raise ValueError('Invalid GeoLocation LT-Soups configuration')


def initialize(args,device):
    import transformers
    config=load_json(args.config);validate_config(config)
    labels,rows,support,summary=verify_split(args.prepared)
    native=download_model('streetclip',args.models_root)
    weights=load_json(native/'verified_weights.json')
    cache_meta=verify_frozen_cache(args.frozen_cache,rows,weights)
    frozen_sha=file_sha256(args.frozen_cache/'features.npy')
    subsets=validate_subsets(args.subsets,rows,labels,config,frozen_sha)
    baseline=verify_sources(args.baseline,labels,rows,summary)
    plan={'version':VERSION,'config':config,'manifest_sha256':MANIFEST,'split_counts':COUNTS,
        'runtime':{'python':platform.python_version(),'torch':str(torch.__version__),
                   'numpy':np.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,
                   **{name:package_version(name) for name in ('scikit-learn','scipy','joblib','threadpoolctl')}},
        'native_weights':weights,'pretrained_cache_sha256':frozen_sha,'cache_fingerprint':cache_meta['fingerprint'],
        'subsets_sha256':file_sha256(args.subsets/'complete.json'),
        'source_sha256':source_hashes(),'baseline_inputs':baseline,
        'initialization':'Same original pretrained StreetCLIP for every member; subset-only warm-up heads',
        'merge':'Average full W0+alpha/r*BA per cap; recursively average in increasing cap order with pretrained anchor',
        'ema':'PyTorch convention: first successful step copied; then old*.99 + new*.01; trainable LoRA A/B and head',
        'selection':'Validation Macro-F1, then Top-1; all seeds sealed before any new test evaluation'}
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json')!=plan:
        raise ValueError('LT-Soups experiment changed; choose a new output')
    atomic_json(args.output/'experiment.json',plan)
    return config,(labels,rows,support,summary),native,subsets,plan


def new_encoder(args,native,device):
    return load_encoder('streetclip',native,device)


def train_seed(args,seed,prepared,config,native,subsets,plan,device):
    labels,rows,support,summary=prepared
    directory=args.output/f'seed_{seed}';directory.mkdir(parents=True,exist_ok=True)
    if (directory/'training_complete.json').exists():
        done=load_json(directory/'training_complete.json')
        if (done['plan_sha256']!=canonical_hash(plan)
                or done['inference_sha256']!=file_sha256(directory/'inference.pt')):
            raise ValueError('Completed seed changed')
        meta=load_json(directory/'features/complete.json')
        if any(file_sha256(directory/'features'/name)!=digest for name,digest in meta['sha256'].items()):
            raise ValueError('Completed seed features changed')
        return done
    train_rows=[r for r in rows if r['split']=='train']
    val_rows=[r for r in rows if r['split']=='val']
    train_ids=[i for i,r in enumerate(rows) if r['split']=='train']
    val_ids=[i for i,r in enumerate(rows) if r['split']=='val']
    frozen=np.load(args.frozen_cache/'features.npy',mmap_mode='r')
    vx=torch.from_numpy(frozen[val_ids].copy()).to(device)
    vy=torch.tensor([int(r['label_id']) for r in val_rows],device=device)
    seed_everything(seed,True)
    anchor=cpu_state(CountryHead(frozen.shape[1],len(labels)))
    stages_delta=[];stages_head=[];member_receipts=[]
    for cap in config['caps']:
        cap_deltas=[];cap_heads=[]
        for branch in range(config['members_per_cap']):
            entry=next(e for e in subsets['subsets'] if e['cap']==cap and e['branch']==branch)
            selected=load_json(args.subsets/entry['file'])
            ids=selected['train_indices'];member_rows=[train_rows[i] for i in ids]
            member_seed=seed+cap*17+branch*100003
            folder=directory/f'members/cap_{cap}_member_{branch}'
            provenance={'plan_sha256':canonical_hash(plan),'subset_sha256':entry['sha256'],
                        'sampling':config['sampling'],'cap':cap,'branch':branch,'experiment_seed':seed}
            tx=torch.from_numpy(frozen[[train_ids[i] for i in ids]].copy()).to(device)
            ty=torch.tensor([int(r['label_id']) for r in member_rows],device=device)
            warm=fit_classifier(folder/'warmup',member_seed,(tx,ty),(vx,vy),labels,support,
                                config['warmup'],provenance,anchor)
            del tx,ty
            head=CountryHead(frozen.shape[1],len(labels)).to(device)
            head.load_state_dict(torch.load(folder/'warmup/best.pt',map_location='cpu',weights_only=True)['head'])
            seed_everything(member_seed,True)
            model,processor=new_encoder(args,native,device)
            attach_lora(model,config['lora'])
            # Verify the actual encoder, its preprocessing, gradient path and
            # zero initial effective adaptation before this independent run.
            if not (folder/'gpu_preflight.json').exists():
                sample=member_rows[:8]
                images=[RawImages(args.root/'data/compressed_dataset',sample)[i][0] for i in range(len(sample))]
                x=encode_train(images,model,processor,device,(672,294))
                expected=torch.from_numpy(frozen[[train_ids[ids[i]] for i in range(len(sample))]].copy()).to(device)
                if float((x*expected).sum(1).min().detach())<.995:
                    raise ValueError('Pretrained StreetCLIP cache/GPU preprocessing mismatch')
                zero=lora_deltas(adapted_state(model),config['lora'])
                if any(bool(value.count_nonzero()) for value in zero.values()):
                    raise ValueError('A member inherited adapted encoder weights')
                target=torch.tensor([int(r['label_id']) for r in sample],device=device)
                (torch.nn.functional.cross_entropy(head(x),target)*1024).backward()
                gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                if (not gradients or not all(torch.isfinite(g).all() for g in gradients)
                        or not any(bool(g.abs().sum()>0) for g in gradients)):
                    raise ValueError('Actual LoRA gradient preflight failed')
                model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True)
                atomic_json(folder/'gpu_preflight.json',{'pretrained_cache_matches':True,
                    'initial_delta_zero':True,'lora_gradient_finite_nonzero':True,'member_seed':member_seed,
                    'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'})
                del x,expected,zero
            receipt=fit_member(folder/'finetune',member_seed,model,head,processor,
                args.root/'data/compressed_dataset',member_rows,val_rows,labels,support,
                config['finetune'],dict(provenance,warmup_sha256=warm['checkpoint_sha256']),encode_fn=encode_train)
            state=torch.load(folder/'finetune/best.pt',map_location='cpu',weights_only=True)
            cap_deltas.append(lora_deltas(state['adapters'],config['lora']));cap_heads.append(state['head'])
            member_receipts.append({'cap':cap,'branch':branch,'seed':member_seed,'subset_sha256':entry['sha256'],**receipt})
            del model,head,processor,state
            if device.type=='cuda':torch.cuda.empty_cache()
        stages_delta.append(average_states(cap_deltas));stages_head.append(average_states(cap_heads))
    del vx,vy
    zero={name:torch.zeros_like(value) for name,value in stages_delta[0].items()}
    candidates=[]
    for old_weight in config['merge']['old_weights']:
        delta=recursive_average(zero,stages_delta,old_weight)
        merged_head=recursive_average(anchor,stages_head,old_weight)
        model,processor=new_encoder(args,native,device);apply_deltas(model,delta)
        head=CountryHead(frozen.shape[1],len(labels)).to(device);head.load_state_dict(merged_head)
        metric=extract_validation(model,head,processor,args.root/'data/compressed_dataset',val_rows,
            labels,support,device,config['finetune'],encode_train)
        candidates.append({'old_weight':old_weight,'val_macro_f1':metric['macro_f1_supported'],
                           'val_top1':metric['top1_accuracy']})
        del model,head,processor
        if device.type=='cuda':torch.cuda.empty_cache()
    selected=max(candidates,key=lambda c:(c['val_macro_f1'],c['val_top1'],c['old_weight']))
    delta=recursive_average(zero,stages_delta,selected['old_weight'])
    merged_head=recursive_average(anchor,stages_head,selected['old_weight'])
    atomic_checkpoint(directory/'merged.pt',{'deltas':delta,'head':merged_head,'selected':selected,
        'lambda_validation':candidates,'members':member_receipts,'native_weights':plan['native_weights']})
    merge_sha=file_sha256(directory/'merged.pt')
    model,processor=new_encoder(args,native,device);apply_deltas(model,delta)
    cache=directory/'features'
    cache_meta=build_cache(cache,rows,args.root/'data/compressed_dataset',model,processor,device,
        {'seed':seed,'version':VERSION,'merged_sha256':merge_sha,'manifest_sha256':MANIFEST,
         'source_sha256':plan['source_sha256'],'native_weights':plan['native_weights']})
    del model,processor
    if device.type=='cuda':torch.cuda.empty_cache()
    gx,crops,y,_=split_cache(cache,rows,device,'train')
    vx,vcrops,vy,_=split_cache(cache,rows,device,'val')
    crt=fit_classifier(directory/'classifier',seed,(gx,y),(vx,vy),labels,support,config['classifier'],
        {'merged_sha256':merge_sha,'features_sha256':cache_meta['sha256'],'plan_sha256':canonical_hash(plan)},merged_head)
    global_head=CountryHead(gx.shape[1],len(labels)).to(device)
    global_head.load_state_dict(torch.load(directory/'classifier/best.pt',map_location='cpu',weights_only=True)['head'])
    with torch.no_grad():base,vbase=global_head(gx),global_head(vx)
    local=fit_reranker(directory/'local',seed,(crops,y,base),(vcrops,vy,vbase),labels,support,device,
        {'merged_sha256':merge_sha,'classifier_sha256':crt['checkpoint_sha256'],
         'cache_fingerprint':cache_meta['fingerprint'],'plan_sha256':canonical_hash(plan)},config=config['reranker'])
    seal={'seed':seed,'merged_sha256':merge_sha,'merge':selected,'classifier':crt,'local':local,
          'test_used_for_selection':False,'plan_sha256':canonical_hash(plan)}
    atomic_json(directory/'selection_sealed_before_test.json',seal)
    atomic_checkpoint(directory/'inference.pt',{'version':VERSION,'seed':seed,'deltas':delta,
        'head':cpu_state(global_head),
        'local_head':torch.load(directory/'local/best.pt',map_location='cpu',weights_only=True)['model'],
        'lambda':local['weight'],'labels':labels,'size':[672,294],'crop_size':336,'scale':25.,
        'native_weights':plan['native_weights'],'manifest_sha256':MANIFEST,
        'selection_sha256':file_sha256(directory/'selection_sealed_before_test.json')})
    done={'seed':seed,'plan_sha256':canonical_hash(plan),'selection':seal,
          'inference_sha256':file_sha256(directory/'inference.pt'),'test_evaluated':False}
    atomic_json(directory/'training_complete.json',done)
    print({'stage':'lt_seed_training_complete','seed':seed,'merge':selected},flush=True)
    return done


def evaluate_all(args,prepared,config,plan,device):
    labels,rows,support,summary=prepared
    sealed=[]
    for seed in config['seeds']:
        directory=args.output/f'seed_{seed}'
        done=load_json(directory/'training_complete.json')
        seal=load_json(directory/'selection_sealed_before_test.json')
        if (done['plan_sha256']!=canonical_hash(plan) or done['selection']!=seal
                or done['inference_sha256']!=file_sha256(directory/'inference.pt')
                or seal['test_used_for_selection']):raise ValueError('Unsealed test evaluation')
        meta=load_json(directory/'features/complete.json')
        if any(file_sha256(directory/'features'/name)!=digest for name,digest in meta['sha256'].items()):
            raise ValueError('Sealed test feature bytes changed')
        bundle=torch.load(directory/'inference.pt',map_location='cpu',weights_only=True)
        if bundle['selection_sha256']!=file_sha256(directory/'selection_sealed_before_test.json'):
            raise ValueError('Inference bundle does not match sealed selections')
        sealed.append({'seed':seed,'selection_sha256':file_sha256(directory/'selection_sealed_before_test.json')})
    atomic_json(args.output/'all_seeds_sealed_before_test.json',{'seeds':sealed,'test_used_for_selection':False})
    results={name:[] for name in ('baseline_release_6433','baseline_release_global','ltsoups_global','ltsoups_rerank')}
    for seed in config['seeds']:
        directory=args.output/f'seed_{seed}'
        state=torch.load(directory/'inference.pt',map_location='cpu',weights_only=True)
        gx,crops,y,records=split_cache(directory/'features',rows,device,'test')
        head=CountryHead(gx.shape[1],len(labels)).to(device);head.load_state_dict(state['head']);head.eval()
        local=CountryHead(gx.shape[1],len(labels)).to(device);local.load_state_dict(state['local_head']);local.eval()
        with torch.no_grad():
            base=head(gx);global_ids=base.topk(5,1).indices;global_scores=base.gather(1,global_ids)
            ids,scores=rerank(base,local_scores(local,crops,'classwise'),state['lambda'])
        if not torch.equal(ids.sort(1).values,global_ids.sort(1).values):
            raise ValueError('LT-Soups reranker changed its global candidate set')
        results['ltsoups_global'].append(evaluate(directory/'ltsoups_global/test',global_ids,global_scores,y,records,
                                                labels,support,MANIFEST,seed))
        results['ltsoups_rerank'].append(evaluate(directory/'ltsoups_rerank/test',ids,scores,y,records,
                                                labels,support,MANIFEST,seed))
        results['baseline_release_6433'].append(load_json(args.baseline/f'seed_{seed}/test/metrics.json'))
        # Matched global-only reference separates soup changes from reranking.
        reference=torch.load(args.baseline/f'seed_{seed}/inference.pt',map_location='cpu',weights_only=True)
        ref_head=CountryHead(gx.shape[1],len(labels)).to(device);ref_head.load_state_dict(reference['head']);ref_head.eval()
        test_ids=[i for i,r in enumerate(rows) if r['split']=='test']
        ref_features=torch.from_numpy(np.load(args.baseline/f'seed_{seed}/features/global.npy',mmap_mode='r')[test_ids].copy()).to(device)
        with torch.no_grad():
            ref_logits=ref_head(ref_features);ref_ids=ref_logits.topk(5,1).indices
        results['baseline_release_global'].append(evaluate(directory/'baseline_release_global/test',ref_ids,
            ref_logits.gather(1,ref_ids),y,records,labels,support,MANIFEST,seed))
    summary_rows=[summarize_results(name,values) for name,values in results.items()]
    base=summary_rows[0]
    comparisons=[{'variant':entry['variant'],'metric':field,'baseline_mean':base[field+'_mean'],
        'candidate_mean':entry[field+'_mean'],'change_percentage_points':100*(entry[field+'_mean']-base[field+'_mean'])}
        for entry in summary_rows[1:] for field in FIELDS]
    save_csv(args.output/'test_mean_std.csv',summary_rows,list(summary_rows[0]))
    save_csv(args.output/'comparison_five_metrics.csv',comparisons,list(comparisons[0]))
    if verify_sources(args.baseline,labels,rows,summary)!=plan['baseline_inputs']:
        raise ValueError('An original baseline artifact changed')
    done={'version':VERSION,'results':summary_rows,'plan':plan,'test_used_for_selection':False,
          'original_baseline_unchanged':True,'all_three_seeds_complete':True,'rerank_top5_preserved':True}
    atomic_json(args.output/'complete.json',done)
    print({'stage':'lt_complete','results':summary_rows},flush=True)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','models-root','frozen-cache','baseline','subsets','config','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();args.root=args.root.resolve()
    for name,value in vars(args).items():
        if isinstance(value,Path) and not value.resolve().is_relative_to(args.root):
            raise ValueError('Path outside authorized HPC project: '+name)
    separate_output(args.output,[args.baseline,args.frozen_cache,args.prepared,args.models_root,
                                 args.subsets,Path(__file__).parent,args.config])
    if not torch.cuda.is_available():raise RuntimeError('Use an allocated Slurm MIG GPU')
    torch.set_num_threads(2);device=torch.device('cuda')
    config,prepared,native,subsets,plan=initialize(args,device)
    for seed in config['seeds']:
        train_seed(args,seed,prepared,config,native,subsets,plan,device)
        torch.cuda.empty_cache()
    evaluate_all(args,prepared,config,plan,device)


if __name__=='__main__':main()
