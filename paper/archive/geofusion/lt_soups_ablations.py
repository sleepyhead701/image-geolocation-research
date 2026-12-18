"""Matched Random-sampling and single-full-train EMA/cRT/rerank controls.

Reuse the original LT-Soups training, EMA, validation selection and evaluation
functions. Single-full-train uses one all-train member and identity interpolation
(old_weight=0), so its materialized backbone is exactly that member's W0+BA.
"""
import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import platform

import numpy as np
import torch

from geobaseline.io import file_sha256,load_json,save_csv
from . import lt_soups_suite as base
from .cache import canonical_hash
from .foundation_backbones import download_model
from .geobench_train import verify_split,verify_frozen_cache,MANIFEST,COUNTS
from .lt_soups_classifier_control import changed_fields,inventory,load_weights
from .lt_soups_math import lora_deltas
from .lt_soups_sampling import build_subsets
from .residual_cache import atomic_json
from .streetclip_crop_experiments import verify_sources,tensors_equal
from .streetclip_extensions import summarize_results
from .streetclip_linear_la_rerank import separate_output,FIELDS

VERSION='lt-soups-matched-ablations-v1'


def validate_ablation(kind,config,reference,max_train):
    difference=set(changed_fields(reference,config))
    if kind=='random':
        if difference!={'sampling'} or config['sampling']!='random':
            raise ValueError('Random control may change only the sampling method')
        base.validate_config(config)
    elif kind=='full_train':
        allowed={'sampling','caps','members_per_cap','merge.old_weights',
                 'merge.include_pretrained_anchor','merge.selection'}
        if (difference!=allowed or config['sampling']!='random' or config['caps']!=[max_train]
                or config['members_per_cap']!=1 or config['merge']['old_weights']!=[0.]
                or config['merge']['include_pretrained_anchor'] is not False
                or config['merge']['selection']!='identity_single_model'):
            raise ValueError('Full-train control requires exactly one unsampled model and no shrinkage')
    else:raise ValueError('Unknown ablation')
    if config['classifier']['tau']!=.5 or config['seeds']!=[406,407,408]:
        raise ValueError('Match the final tau=.5 three-seed K-Means method')


def verify_identity(directory,config):
    merged=load_weights(directory/'merged.pt')
    member=directory/f'members/cap_{config["caps"][0]}_member_0/finetune/best.pt'
    state=load_weights(member)
    expected=lora_deltas(state['adapters'],config['lora'])
    if (merged['selected']['old_weight']!=0. or len(merged['members'])!=1
            or merged['deltas'].keys()!=expected.keys() or not tensors_equal(merged['head'],state['head'])):
        raise ValueError('The full-train control was averaged or shrunk')
    for name,value in expected.items():
        if not torch.allclose(merged['deltas'][name],value,atol=1e-7,rtol=1e-6):
            raise ValueError('The full-train control delta was averaged or shrunk')
    return {'member_checkpoint_sha256':file_sha256(member),'identity_verified':True,
            'delta_max_abs_error':max(float((merged['deltas'][k]-expected[k]).abs().max()) for k in expected)}


def initialize(args):
    import transformers
    config=load_json(args.config);reference=load_json(args.reference_config)
    labels,rows,support,summary=verify_split(args.prepared)
    train=[r for r in rows if r['split']=='train'];counts=Counter(int(r['label_id']) for r in train)
    validate_ablation(args.kind,config,reference,max(counts.values()))
    reference_plan=load_json(args.reference_run/'experiment.json')
    reference_complete=load_json(args.reference_run/'complete.json')
    if (reference_plan['config']!=reference or not reference_complete['all_three_seeds_complete']
            or reference_complete['test_used_for_selection']):
        raise ValueError('Reference is not the sealed final K-Means tau=.5 reranker method')
    native=download_model('streetclip',args.models_root)
    weights=load_json(native/'verified_weights.json')
    cache_meta=verify_frozen_cache(args.frozen_cache,rows,weights)
    frozen_sha=file_sha256(args.frozen_cache/'features.npy')
    if args.kind=='full_train':
        train_ids=[i for i,r in enumerate(rows) if r['split']=='train']
        frozen=np.load(args.frozen_cache/'features.npy',mmap_mode='r')
        subsets=build_subsets(args.subsets,train,frozen[train_ids],labels,config,
            {'manifest_sha256':MANIFEST,'frozen_features_sha256':frozen_sha,
             'pretrained_revision':weights['spec']['revision'],'features_fit':'All train records retained; no clustering'})
    subsets=base.validate_subsets(args.subsets,rows,labels,config,frozen_sha)
    if args.kind=='full_train':
        assert len(subsets['subsets'])==1
        chosen=load_json(args.subsets/subsets['subsets'][0]['file'])
        if chosen['train_indices']!=list(range(len(train))):raise ValueError('Full-train control omitted an image')
    baseline=verify_sources(args.baseline,labels,rows,summary)
    if baseline!=reference_plan['baseline_inputs']:raise ValueError('Published baseline changed')
    protected_paths={'kmeans_reranker':args.reference_run,
        'kmeans_classifier':Path(reference_plan['classifier_run']),
        'kmeans_original':Path(reference_plan['source_run'])}
    if any(not p.resolve().is_relative_to(args.root) for p in protected_paths.values()):
        raise ValueError('Protected input leaves authorized root')
    protected={name:inventory(path) for name,path in protected_paths.items()}
    previous_runtime=load_json(protected_paths['kmeans_original']/'experiment.json')['runtime']
    current_runtime={'python':platform.python_version(),'torch':str(torch.__version__),
                   'numpy':np.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,
                   **{name:version(name) for name in ('scikit-learn','scipy','joblib','threadpoolctl')}}
    for name in ('torch','numpy','transformers','cuda'):
        if current_runtime[name]!=previous_runtime[name]:
            raise ValueError('Match original training runtime before submitting: '+name)
    plan={'version':VERSION,'kind':args.kind,'config':config,'manifest_sha256':MANIFEST,'split_counts':COUNTS,
        'native_weights':weights,'pretrained_cache_sha256':frozen_sha,'cache_fingerprint':cache_meta['fingerprint'],
        'subsets_sha256':file_sha256(args.subsets/'complete.json'),'baseline_inputs':baseline,
        'reference_run':str(args.reference_run),'reference_config_sha256':file_sha256(args.reference_config),
        'source_sha256':dict(base.source_hashes(),lt_soups_ablations=file_sha256(Path(__file__))),
        'runtime':current_runtime,
        'protected_paths':{k:str(v) for k,v in protected_paths.items()},
        'protected_inventory_sha256':canonical_hash(protected),
        'selection':'Same member EMA, merge, cRT and reranker validation selection; all three seeds sealed before test',
        'single_model_identity':args.kind=='full_train',
        'phase_seeds':'Original rule: experiment_seed + cap*17 + branch*100003',
        'frozen_reference':'Job 254421, final K-Means classifier tau=.5 plus retrained reranker'}
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json')!=plan:
        raise ValueError('Ablation resume provenance changed')
    atomic_json(args.output/'experiment.json',plan)
    atomic_json(args.output/'protected_input_inventory.json',protected)
    return config,(labels,rows,support,summary),native,subsets,plan


def finish(args,prepared,config,plan,device):
    identities={}
    if args.kind=='full_train':
        identities={str(seed):verify_identity(args.output/f'seed_{seed}',config) for seed in config['seeds']}
    complete=base.evaluate_all(args,prepared,config,plan,device)
    protected=load_json(args.output/'protected_input_inventory.json')
    for name,path in plan['protected_paths'].items():
        if inventory(Path(path))!=protected[name]:raise ValueError('An old result/checkpoint changed: '+name)
    current=[load_json(args.reference_run/f'seed_{seed}/classifier_tau05_retrained_rerank/test/metrics.json')
             for seed in config['seeds']]
    ref=summarize_results('kmeans_tau05_retrained_rerank',current)
    new=next(r for r in complete['results'] if r['variant']=='ltsoups_rerank')
    comparisons=[{'kind':args.kind,'reference':ref['variant'],'metric':field,
                  'reference_mean':ref[field+'_mean'],'candidate_mean':new[field+'_mean'],
                  'delta_percentage_points':100*(new[field+'_mean']-ref[field+'_mean'])} for field in FIELDS]
    save_csv(args.output/'comparison_vs_kmeans.csv',comparisons,list(comparisons[0]))
    done={**complete,'version':VERSION,'kind':args.kind,'old_reference_inputs_unchanged':True,
          'protected_artifact_counts':{k:len(v) for k,v in protected.items()},
          'single_model_identity_checks':identities,'kmeans_reference':ref,'comparison_vs_kmeans':comparisons}
    atomic_json(args.output/'ablation_complete.json',done)
    print({'stage':'matched_ablation_complete','kind':args.kind,'comparison_vs_kmeans':comparisons},flush=True)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind',choices=('random','full_train'),required=True)
    for name in ('root','prepared','models-root','frozen-cache','baseline','subsets','config',
                 'reference-config','reference-run','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();args.root=args.root.resolve()
    for name,value in vars(args).items():
        if isinstance(value,Path) and not value.resolve().is_relative_to(args.root):
            raise ValueError('Path outside authorized project: '+name)
    inputs=[args.baseline,args.frozen_cache,args.prepared,args.models_root,args.config,
            args.reference_run,args.reference_config,Path(__file__).parent]
    if args.kind=='random':inputs.append(args.subsets)
    separate_output(args.output,inputs)
    if args.kind=='full_train' and not args.subsets.resolve().is_relative_to(Path(__file__).parents[1].resolve()):
        raise ValueError('Generate all-train subset metadata only inside the new source snapshot')
    if not torch.cuda.is_available():raise RuntimeError('Use one Slurm allocated MIG GPU')
    torch.set_num_threads(2);device=torch.device('cuda')
    config,prepared,native,subsets,plan=initialize(args)
    for seed in config['seeds']:
        base.train_seed(args,seed,prepared,config,native,subsets,plan,device)
        if args.kind=='full_train':verify_identity(args.output/f'seed_{seed}',config)
        torch.cuda.empty_cache()
    finish(args,prepared,config,plan,device)


if __name__=='__main__':main()
