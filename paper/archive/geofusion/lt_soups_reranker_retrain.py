"""Retrain only the local reranker for the sealed tau=.5 LT-Soups classifiers."""
import argparse
from pathlib import Path

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, save_csv
from .cache import canonical_hash
from .foundation_train import CountryHead
from .geobench_train import verify_split, MANIFEST, COUNTS
from .lt_soups_classifier_control import inventory, global_split, load_weights, SEEDS, validate_control_config
from .lt_soups_math import atomic_checkpoint
from .residual_cache import atomic_json
from .streetclip_crop_experiments import verify_sources, tensors_equal
from .streetclip_extensions import summarize_results
from .streetclip_linear_la_rerank import separate_output, FIELDS
from .streetclip_lora_rerank import fit_reranker, verify_replay, CONFIG
from .streetclip_rerank import evaluate, local_scores, rerank, WEIGHTS


VERSION = 'lt-soups-tau05-reranker-retrain-v1'


def validate_config(config, classifier_plan):
    if (config != classifier_plan['config'] or config['seeds'] != list(SEEDS)
            or config['classifier']['tau'] != .5 or config['reranker'] != CONFIG):
        raise ValueError('Reuse the original tau=.5 classifiers and unchanged 60-epoch reranker protocol')


def source_hashes():
    from . import lt_soups_classifier_control, streetclip_lora_rerank, streetclip_rerank, foundation_train
    from geobaseline import metrics
    paths = [Path(__file__), *(Path(m.__file__) for m in
             (lt_soups_classifier_control, streetclip_lora_rerank, streetclip_rerank, foundation_train, metrics))]
    return {p.name: file_sha256(p) for p in paths}


def initialize(args):
    labels, rows, support, summary = verify_split(args.prepared)
    config = load_json(args.config)
    prior = load_json(args.classifier_run/'experiment.json')
    validate_config(config, prior)
    complete = load_json(args.classifier_run/'complete.json')
    old = load_json(args.source_run/'experiment.json')
    validate_control_config(old['config'], config)
    if (not complete['all_three_seeds_complete'] or not complete['original_inputs_unchanged']
            or complete['test_used_for_selection'] or prior['manifest_sha256'] != MANIFEST
            or Path(prior['source_run']).resolve() != args.source_run.resolve()):
        raise ValueError('Expected completed classifier control job 254390 and its original cache')
    baseline = verify_sources(args.baseline, labels, rows, summary)
    if baseline != prior['baseline_inputs']:
        raise ValueError('Published baseline changed')
    proof = {}
    for seed in SEEDS:
        d = args.classifier_run/f'seed_{seed}'
        cache = args.source_run/f'seed_{seed}/features'
        done = load_json(d/'training_complete.json')
        sha = file_sha256(d/'inference.pt')
        state = load_weights(d/'inference.pt')
        head_sha = file_sha256(d/'classifier/best.pt')
        if (sha != done['inference_sha256'] or head_sha != done['selection']['classifier']['checkpoint_sha256']
                or done['selection']['classifier']['spec']['config'] != config['classifier']
                or not tensors_equal(state['head'], load_weights(d/'classifier/best.pt')['head'])
                or state['labels'] != labels or state['seed'] != seed or state['manifest_sha256'] != MANIFEST
                or state['classifier_control']['tau'] != .5):
            raise ValueError('Tau=.5 classifier checkpoint differs from the sealed selection')
        original = load_weights(args.source_run/f'seed_{seed}/inference.pt')
        if not tensors_equal(original['deltas'], state['deltas']):
            raise ValueError('Classifier control changed the merged backbone')
        meta = load_json(cache/'complete.json')
        if (meta['sha256'] != prior['source_inputs'][str(seed)]['cache_sha256']
                or meta['images'] != len(rows) or meta['dimension'] != 768
                or load_json(cache/'paths.json') != [r['relative_path'] for r in rows]):
            raise ValueError('Cache provenance differs from the tau=.5 control')
        for name, checksum in meta['sha256'].items():
            if file_sha256(cache/name) != checksum:
                raise ValueError('Original feature cache changed')
        for name, shape in [('global.npy', (len(rows),768)), ('crops.npy', (len(rows),4,768))]:
            x = np.load(cache/name, mmap_mode='r')
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError('Invalid old global/crop cache')
        proof[str(seed)] = {'classifier_bundle_sha256': sha, 'classifier_checkpoint_sha256': head_sha,
                           'cache_sha256': meta['sha256'], 'cache_fingerprint': meta['fingerprint']}
    protected = {'source_run': inventory(args.source_run), 'classifier_run': inventory(args.classifier_run)}
    plan = {'version': VERSION, 'config': config, 'manifest_sha256': MANIFEST, 'split_counts': COUNTS,
            'source_run': str(args.source_run), 'classifier_run': str(args.classifier_run),
            'source_job_id': '237631', 'classifier_job_id': '254390', 'inputs': proof,
            'baseline_inputs': baseline, 'source_sha256': source_hashes(),
            'protected_inventory_sha256': canonical_hash(protected), 'lambda_grid': list(WEIGHTS),
            'classifier_training_runs': 0, 'encoder_training_runs': 0, 'reranker_training_runs': 3,
            'reranker_initialization': 'Fresh seeded cosine head, same baseline fit_reranker implementation',
            'selection': 'Validation Macro-F1, Top-1, lower lambda, earlier epoch; epoch0/lambda0 included; all seeds sealed before test'}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json') != plan:
        raise ValueError('Reranker resume provenance changed')
    atomic_json(args.output/'protected_input_inventory.json', protected)
    atomic_json(args.output/'experiment.json', plan)
    return config, (labels, rows, support, summary), plan


def crop_split(cache, ids, device):
    return torch.from_numpy(np.load(cache/'crops.npy', mmap_mode='r')[ids].copy()).to(device)


def train_seed(args, seed, prepared, config, plan, device):
    labels, rows, support, _ = prepared
    d = args.output/f'seed_{seed}'
    old = args.classifier_run/f'seed_{seed}'
    cache = args.source_run/f'seed_{seed}/features'
    bundle = load_weights(old/'inference.pt')
    x, y, _, ids = global_split(cache, rows, 'train', device)
    vx, vy, _, vids = global_split(cache, rows, 'val', device)
    crops, vcrops = crop_split(cache, ids, device), crop_split(cache, vids, device)
    head = CountryHead(x.shape[-1], len(labels), scale=bundle['scale']).to(device).eval().requires_grad_(False)
    head.load_state_dict(bundle['head'])
    with torch.no_grad():
        base, vbase = head(x), head(vx)
    del x, vx, head
    provenance = {'plan_sha256': canonical_hash(plan), 'inputs': plan['inputs'][str(seed)],
                  'global_classifier': 'Immutable job 254390 tau=.5 classifier', 'encoder_frozen': True}
    local = fit_reranker(d/'local', seed, (crops, y, base), (vcrops, vy, vbase), labels, support,
                         device, provenance, config=config['reranker'])
    seal = {'seed': seed, 'local': local, 'inputs': plan['inputs'][str(seed)],
            'plan_sha256': canonical_hash(plan), 'test_used_for_selection': False}
    atomic_json(d/'selection_sealed_before_test.json', seal)
    updated = dict(bundle, local_head=load_weights(d/'local/best.pt')['model'],
                   selection_sha256=file_sha256(d/'selection_sealed_before_test.json'),
                   reranker_retrained={'version': VERSION, 'source_bundle_sha256': plan['inputs'][str(seed)]['classifier_bundle_sha256']})
    updated['lambda'] = local['weight']
    if not tensors_equal(updated['head'], bundle['head']) or not tensors_equal(updated['deltas'], bundle['deltas']):
        raise ValueError('Reranker training changed the frozen classifier or backbone')
    atomic_checkpoint(d/'inference.pt', updated)
    done = {'seed': seed, 'selection': seal, 'plan_sha256': canonical_hash(plan),
            'inference_sha256': file_sha256(d/'inference.pt'), 'test_evaluated': False}
    atomic_json(d/'training_complete.json', done)
    print({'stage':'reranker_retrain_sealed','seed':seed,'epoch':local['epoch'],
           'lambda':local['weight'],'val_macro_f1':local['val_macro_f1']}, flush=True)
    return done


def evaluate_all(args, prepared, config, plan, device):
    labels, rows, support, summary = prepared
    seals = []
    for seed in SEEDS:
        d = args.output/f'seed_{seed}'
        done, seal = load_json(d/'training_complete.json'), load_json(d/'selection_sealed_before_test.json')
        if (done['plan_sha256'] != canonical_hash(plan) or done['selection'] != seal
                or seal['test_used_for_selection'] or file_sha256(d/'inference.pt') != done['inference_sha256']):
            raise ValueError('Unsealed reranker selection')
        seals.append({'seed':seed,'selection_sha256':file_sha256(d/'selection_sealed_before_test.json')})
    atomic_json(args.output/'all_seeds_sealed_before_test.json', {'seeds':seals,'test_used_for_selection':False})
    names = ('baseline_release_6433','classifier_tau05_global','classifier_tau05_fixed_rerank',
             'ltsoups_tau1_rerank','classifier_tau05_retrained_rerank')
    results = {name:[] for name in names}
    replays = []
    for seed in SEEDS:
        d = args.output/f'seed_{seed}'
        old = args.classifier_run/f'seed_{seed}'
        state, original = load_weights(d/'inference.pt'), load_weights(old/'inference.pt')
        if not tensors_equal(state['head'], original['head']) or not tensors_equal(state['deltas'], original['deltas']):
            raise ValueError('Frozen classifier or encoder tensors changed')
        cache = args.source_run/f'seed_{seed}/features'
        x,y,records,ids = global_split(cache,rows,'test',device)
        crops = crop_split(cache,ids,device)
        head = CountryHead(x.shape[-1],len(labels),scale=state['scale']).to(device).eval()
        local = CountryHead(x.shape[-1],len(labels),scale=state['scale']).to(device).eval()
        head.load_state_dict(state['head']); local.load_state_dict(state['local_head'])
        with torch.no_grad():
            base=head(x); global_ids=base.topk(5,dim=1).indices
            ranked,scores=rerank(base,local_scores(local,crops,'classwise'),state['lambda'])
        replay=verify_replay(base,records,old/'classifier_tau05_global/test',labels,support)
        replays.append({'seed':seed,**replay})
        if not torch.equal(global_ids.sort(1).values,ranked.sort(1).values):
            raise ValueError('Reranker changed the frozen global candidate set')
        results['classifier_tau05_global'].append(evaluate(d/'classifier_tau05_global/test',global_ids,
            base.gather(1,global_ids),y,records,labels,support,MANIFEST,seed))
        results['classifier_tau05_retrained_rerank'].append(evaluate(d/'classifier_tau05_retrained_rerank/test',
            ranked,scores,y,records,labels,support,MANIFEST,seed))
        for name,path in [('baseline_release_6433',args.baseline/f'seed_{seed}/test/metrics.json'),
                          ('classifier_tau05_fixed_rerank',old/'classifier_tau05_fixed_rerank/test/metrics.json'),
                          ('ltsoups_tau1_rerank',args.source_run/f'seed_{seed}/ltsoups_rerank/test/metrics.json')]:
            metric=load_json(path)
            if metric['seed']!=seed or metric['manifest_sha256']!=MANIFEST or metric['samples']!=COUNTS['test']:
                raise ValueError('Reference metrics use another seed or split')
            results[name].append(metric)
    summary_rows=[summarize_results(name,values) for name,values in results.items()]
    comparisons=[{'variant':summary_rows[-1]['variant'],'reference':ref['variant'],'metric':field,
        'reference_mean':ref[field+'_mean'],'candidate_mean':summary_rows[-1][field+'_mean'],
        'delta_percentage_points':100*(summary_rows[-1][field+'_mean']-ref[field+'_mean'])}
        for ref in summary_rows[:-1] for field in FIELDS]
    save_csv(args.output/'test_mean_std.csv',summary_rows,list(summary_rows[0]))
    save_csv(args.output/'comparison_five_metrics.csv',comparisons,list(comparisons[0]))
    protected=load_json(args.output/'protected_input_inventory.json')
    for name in ('source_run','classifier_run'):
        if inventory(getattr(args,name))!=protected[name]:
            raise ValueError('An original input artifact changed: '+name)
    if verify_sources(args.baseline,labels,rows,summary)!=plan['baseline_inputs']:
        raise ValueError('Published baseline changed')
    done={'version':VERSION,'plan':plan,'results':summary_rows,'all_three_seeds_complete':True,
          'test_used_for_selection':False,'original_inputs_unchanged':True,'training_runs':3,
          'classifier_retrained':False,'encoder_retrained':False,'reranker_retrained':True,
          'rerank_top5_preserved':True,'global_replay_passed':True,'global_replays':replays,
          'protected_artifact_counts':{name:len(values) for name,values in protected.items()}}
    atomic_json(args.output/'complete.json',done)
    print({'stage':'reranker_retrain_complete','results':summary_rows},flush=True)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','classifier-run','source-run','baseline','config','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();args.root=args.root.resolve()
    if any(isinstance(v,Path) and not v.resolve().is_relative_to(args.root) for v in vars(args).values()):
        raise ValueError('Path outside authorized HPC root')
    separate_output(args.output,[args.source_run,args.classifier_run,args.baseline,args.prepared,args.config,Path(__file__).parent])
    if not torch.cuda.is_available():raise RuntimeError('Use one Slurm allocated MIG GPU')
    torch.set_num_threads(2);device=torch.device('cuda')
    config,prepared,plan=initialize(args)
    for seed in SEEDS:
        train_seed(args,seed,prepared,config,plan,device)
        torch.cuda.empty_cache()
    evaluate_all(args,prepared,config,plan,device)


if __name__=='__main__':main()
