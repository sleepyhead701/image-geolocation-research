"""Three-seed adaptive candidates, matched ranking-loss ablations, and their fusion."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, save_csv
from geobaseline.runtime import seed_everything
from .cache import canonical_hash
from .candidate_methods import (FIXED, coverage_metrics, global_order, policy_sizes,
    rank_candidates, ranking_loss, select_policies)
from .durable_json import atomic_json as durable_json
from .foundation_backbones import download_model
from .foundation_train import CountryHead, classifier_loss
from .fulltrain_clahe_study import verify_uniform, load_uniform
from .fulltrain_dense_study import (SEEDS, load_heads, make_encoder, split_features,
    dense_tensor, verify_base)
from .geobench_train import MANIFEST, verify_split
from .lt_soups_math import atomic_checkpoint
from .streetclip_extensions import summarize_results
from .streetclip_lora_rerank import split_cache, verify_replay
from .streetclip_rerank import evaluate, local_scores, rank_report
from .streetclip_xai_rerank import lock_candidates

VERSION = 'country-candidate-study-v1'
ARMS = ('la_control', 'listwise', 'pairwise')
MODES = ('adaptive', 'ranking', 'combined')


def atomic_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    durable_json(path, value)


def targets_rows(rows, split, device):
    selected = [r for r in rows if r['split'] == split]
    return torch.tensor([int(r['label_id']) for r in selected], device=device), selected


def split_data(config, out, scratch, seed, split, rows, proof, device, native):
    head, local, state = load_heads(Path(config['base_run']), seed, config['labels'], device)
    uniform, uniform_state = load_uniform(config, seed, device)
    model, processor = make_encoder(config, state, native, device)
    split_features(config, out, scratch, seed, split, rows, model, processor, head, device, proof, 'uniform_dense')
    del model, processor; torch.cuda.empty_cache()
    gx, crops, y, records = split_cache(Path(config['base_run'])/f'seed_{seed}/features', rows, device, split)
    dense = dense_tensor(scratch, seed, split, device)
    with torch.no_grad():
        g = head(gx); l = local_scores(local, crops, 'classwise'); d = local_scores(uniform, dense, 'classwise')
        s = g+state['lambda']*l+uniform_state['weight']*d
        order = global_order(g); gap = g.topk(2,1).values.diff(dim=1).abs().squeeze(1)
    table = {'scores': s, 'order': order, 'gap': gap, 'branches': torch.stack((l.argmax(1),d.argmax(1)),1)}
    return {'global': g, 'crops': crops, 'dense': dense, 'y': y, 'records': records, 'table': table,
            'local': local, 'uniform': uniform, 'lambda': state['lambda'], 'beta': uniform_state['weight']}


def table_spec(config, seed, split, records, origin):
    spec = {'version': VERSION, 'seed': seed, 'split': split, 'origin': origin, 'manifest_sha256': MANIFEST,
            'paths_sha256': canonical_hash([r['relative_path'] for r in records]),
            'base_sha256': config['expected_inputs'][str(seed)]['inference.pt'],
            'uniform_sha256': config['expected_uniform'][str(seed)]['inference.pt']['sha256'],
            'images': len(records), 'classes': 124}
    if origin=='selected_ranking':
        ranking=Path(config['output_root'])/'ranking'
        chosen=load_json(ranking/'selection_sealed_before_test.json')['chosen_ranking_arm']
        directory=ranking/f'seed_{seed}/{chosen}'
        actual=file_sha256(directory/'best.pt')
        if actual!=load_json(directory/'training_complete.json')['checkpoint_sha256']:
            raise ValueError('Ranking head changed before score transfer')
        spec.update(ranking_selection_sha256=file_sha256(ranking/'selection_sealed_before_test.json'),
                    ranking_arm=chosen,ranking_head_sha256=actual)
    return spec


def save_table(directory, table, spec):
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {name: t.detach().cpu().numpy().astype(np.float32 if name in ('scores','gap') else np.uint8)
              for name,t in table.items()}
    temporary = directory/'scores.npz.tmp'
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(directory/'scores.npz')
    atomic_json(directory/'complete.json', {'spec': spec, 'sha256': file_sha256(directory/'scores.npz')})


def load_table(directory, spec, device):
    meta = load_json(directory/'complete.json'); p = directory/'scores.npz'
    if meta['spec'] != spec or file_sha256(p) != meta['sha256']: raise ValueError('Score handoff changed')
    with np.load(p, allow_pickle=False) as arrays: data = {k: arrays[k] for k in arrays.files}
    n = spec['images']
    if (set(data) != {'scores','gap','order','branches'} or data['scores'].shape != (n,124)
            or data['order'].shape != (n,124) or data['gap'].shape != (n,)
            or data['branches'].shape != (n,2) or not np.isfinite(data['scores']).all()
            or not np.isfinite(data['gap']).all() or data['scores'].dtype != np.float32
            or data['gap'].dtype != np.float32 or data['order'].dtype != np.uint8
            or data['branches'].dtype != np.uint8 or (data['branches'] >= 124).any()
            or not np.array_equal(np.sort(data['order'],axis=1),np.broadcast_to(np.arange(124),(n,124)))):
        raise ValueError('Invalid score handoff schema')
    return {k: torch.from_numpy(a).to(device=device, dtype=torch.float32 if k in ('scores','gap') else torch.long)
            for k,a in data.items()}


def seal(out, value):
    atomic_json(out/'selection_sealed_before_test.json', value)
    atomic_json(out/'all_seeds_sealed_before_test.json', {
        'seeds': list(SEEDS), 'selection_sha256': file_sha256(out/'selection_sealed_before_test.json'),
        'test_used_for_selection': False})


def assert_sealed(out):
    marker = load_json(out/'all_seeds_sealed_before_test.json')
    if marker['seeds'] != list(SEEDS) or marker['selection_sha256'] != file_sha256(out/'selection_sealed_before_test.json'):
        raise ValueError('Validation selection changed after sealing')


def export_policies(config, out, tables, rows, labels, support, selection, origin):
    results = {p: [] for p in [*FIXED,'B4_adaptive']}
    for seed,table in tables.items():
        y, records = targets_rows(rows, 'test', table['scores'].device)
        predictions = {}; coverage = {}
        for policy in results:
            sizes = policy_sizes(table, policy, selection['adaptive_threshold'])
            ids, scores = rank_candidates(table['scores'], table['order'], sizes)
            metric = rank_report(ids, y, labels, support)[0]
            metric.update(manifest_sha256=MANIFEST, seed=seed, split='test', variant=policy,
                          candidate_selection_origin=origin, test_used_for_selection=False)
            atomic_json(out/f'seed_{seed}/{policy}/test/metrics.json', metric)
            extra = coverage_metrics(table,ids,y,sizes,support)
            atomic_json(out/f'seed_{seed}/{policy}/test/candidate_coverage.json', extra)
            predictions[policy] = ids.cpu().numpy().astype(np.uint8)
            predictions[policy+'_k'] = sizes.cpu().numpy().astype(np.uint8)
            coverage[policy] = extra
            results[policy].append(metric)
            if policy == selection['chosen_policy']:
                evaluate(out/f'seed_{seed}/validation_selected/test',ids,scores,y,records,labels,support,MANIFEST,seed)
        p = out/f'seed_{seed}/all_variants_predictions.npz'
        with p.open('wb') as stream: np.savez_compressed(stream, **predictions)
        atomic_json(out/f'seed_{seed}/prediction_index.json',{
            'sha256':file_sha256(p),'paths_sha256':canonical_hash([r['relative_path'] for r in records]),
            'labels':labels,'all_variants_return_five':True})
        # Selecting and reranking by exactly the same S cannot distinguish Top10/20/all.
        # Compare score values: equal-score countries may have backend-specific
        # topk tie orders, without changing this mathematical redundancy.
        expected = table['scores'].topk(5,1).values
        for k in [10,20,124]:
            pool = table['scores'].topk(k,1).indices
            chosen = table['scores'].gather(1,pool).topk(5,1).values
            if not torch.equal(chosen, expected):
                raise ValueError('Same-score candidate redundancy check failed')
    return {p:summarize_results(p,v) for p,v in results.items()}


def adaptive_run(config,out,scratch,labels,rows,support,proof,device,native):
    val = {}; vy = {}
    for seed in SEEDS:
        data = split_data(config,out,scratch,seed,'val',rows,proof,device,native)
        val[seed] = {k:v.cpu() for k,v in data['table'].items()}; vy[seed] = data['y'].cpu()
        save_table(out/f'seed_{seed}/handoff/val', data['table'], table_spec(config,seed,'val',data['records'],'frozen_uniform'))
        del data; torch.cuda.empty_cache()
    selection = select_policies(val,vy,labels,support); seal(out,selection)
    tables = {}
    for seed in SEEDS:
        assert_sealed(out)
        data = split_data(config,out,scratch,seed,'test',rows,proof,device,native)
        replay = verify_replay(lock_candidates(data['table']['scores'],data['global']),data['records'],
            Path(config['uniform_run'])/f'seed_{seed}/uniform_dense/test',labels,support)
        atomic_json(out/f'seed_{seed}/baseline6572_replay.json',replay)
        save_table(out/f'seed_{seed}/handoff/test', data['table'], table_spec(config,seed,'test',data['records'],'frozen_uniform'))
        tables[seed] = {k:v.cpu() for k,v in data['table'].items()}
        del data; torch.cuda.empty_cache()
    return {'selection':selection,'results':list(export_policies(config,out,tables,rows,labels,support,selection,'frozen_uniform').values()),
            'same_score_prefilter_is_redundant':True}


def fit_heads(config,out,seed,arm,train,val,labels,support,device):
    directory = out/f'seed_{seed}/{arm}'; directory.mkdir(parents=True,exist_ok=True)
    seed_everything(seed,True)
    local = copy.deepcopy(train['local']).requires_grad_(True)
    dense = copy.deepcopy(train['uniform']).requires_grad_(True)
    parameters = list(local.parameters())+list(dense.parameters())
    optimizer = torch.optim.AdamW(parameters,lr=.001,weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-5)
    counts = torch.tensor([int(r['train']) for r in support],device=device)
    candidates = train['table']['order'][:,:5]
    eligible = (candidates == train['y'][:,None]).any(1)
    base_ids,_ = rank_candidates(val['table']['scores'],val['table']['order'],torch.full_like(val['y'],5))
    initial = rank_report(base_ids,val['y'],labels,support)[0]
    best = (initial['macro_f1_supported'],initial['top1_accuracy'],0)
    selected = {'epoch':0,'val_macro_f1':best[0],'val_top1':best[1]}
    def checkpoint():
        atomic_checkpoint(directory/'best.pt',{'local':local.state_dict(),'dense':dense.state_dict(),
            'selection':selected,'arm':arm,'seed':seed,'lambda':train['lambda'],'beta':train['beta'],
            'local_scale':local.scale,'dense_scale':dense.scale,
            'base_sha256':config['expected_inputs'][str(seed)]['inference.pt'],
            'uniform_sha256':config['expected_uniform'][str(seed)]['inference.pt']['sha256']})
    checkpoint(); history = []
    for epoch in range(1,config['epochs']+1):
        seed_everything(seed+epoch,True); local.train(); dense.train()
        ce_sum = 0.; rank_sum = 0.; n = 0; n_rank = 0
        for ids in torch.randperm(len(train['y']),device=device).split(512):
            optimizer.zero_grad(set_to_none=True)
            scores = train['global'][ids]+train['lambda']*local_scores(local,train['crops'][ids],'classwise')+train['beta']*local_scores(dense,train['dense'][ids],'classwise')
            ce = classifier_loss(scores,train['y'][ids],'logit_adjusted',counts,.5)
            if arm == 'la_control': rank = scores.sum()*0.; ok = eligible[ids]
            else: rank,ok = ranking_loss(scores,train['y'][ids],candidates[ids],arm,config['margin'],config['hard_negatives'])
            loss = ce+config['ranking_alpha']*rank
            if not torch.isfinite(loss): raise ValueError('Non-finite candidate loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(parameters,5.); optimizer.step()
            ce_sum += float(ce.detach())*len(ids); rank_sum += float(rank.detach())*int(ok.sum()); n += len(ids); n_rank += int(ok.sum())
        scheduler.step(); local.eval(); dense.eval()
        with torch.no_grad():
            scores = val['global']+train['lambda']*local_scores(local,val['crops'],'classwise')+train['beta']*local_scores(dense,val['dense'],'classwise')
            ids,_ = rank_candidates(scores,val['table']['order'],torch.full_like(val['y'],5))
            metric = rank_report(ids,val['y'],labels,support)[0]
        entry = {'epoch':epoch,'val_macro_f1':metric['macro_f1_supported'],'val_top1':metric['top1_accuracy'],
                 'train_ce':ce_sum/n,'train_ranking':rank_sum/max(n_rank,1),'eligible_train_images':int(eligible.sum())}
        history.append(entry)
        key = (entry['val_macro_f1'],entry['val_top1'],-epoch)
        if key > best:
            best = key; selected = {'epoch':epoch,'val_macro_f1':key[0],'val_top1':key[1]}; checkpoint()
        if epoch == 1 or epoch%10 == 0: print(json.dumps({'stage':'candidate_heads','arm':arm,'seed':seed,**entry}),flush=True)
    save_csv(directory/'validation_history.csv',history,list(history[0]))
    selected.update(arm=arm,seed=seed,checkpoint_sha256=file_sha256(directory/'best.pt'),
                    ranking_alpha=0. if arm=='la_control' else config['ranking_alpha'])
    atomic_json(directory/'training_complete.json',selected)
    return selected


def arm_table(config,out,seed,arm,data,device):
    directory = out/f'seed_{seed}/{arm}'; selected = load_json(directory/'training_complete.json')
    if file_sha256(directory/'best.pt') != selected['checkpoint_sha256']: raise ValueError('Selected ranking head changed')
    state = torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    local = CountryHead(768,124,scale=state['local_scale']).to(device)
    dense = CountryHead(768,124,scale=state['dense_scale']).to(device)
    local.load_state_dict(state['local']); dense.load_state_dict(state['dense']); local.eval(); dense.eval()
    with torch.no_grad():
        l = local_scores(local,data['crops'],'classwise'); d = local_scores(dense,data['dense'],'classwise')
        scores = data['global']+state['lambda']*l+state['beta']*d
    return dict(data['table'],scores=scores,branches=torch.stack((l.argmax(1),d.argmax(1)),1))


def load_handoff(config,seed,split,rows,device,mode='adaptive',origin='frozen_uniform'):
    _,records = targets_rows(rows,split,device)
    return load_table(Path(config['output_root'])/mode/f'seed_{seed}/handoff/{split}',
                      table_spec(config,seed,split,records,origin),device)


def ranking_run(config,out,scratch,labels,rows,support,proof,device,native):
    selections = {a:[] for a in ARMS}
    for seed in SEEDS:
        train = split_data(config,out,scratch,seed,'train',rows,proof,device,native)
        val = split_data(config,out,scratch,seed,'val',rows,proof,device,native)
        eligible = (train['table']['order'][:,:5] == train['y'][:,None]).any(1)
        cohort = torch.tensor([int(r['unique_images']) for r in support],device=device)[train['y']]
        atomic_json(out/f'seed_{seed}/ranking_train_coverage.json', {
            name:{'images':int(mask.sum()),'eligible':int((mask & eligible).sum())}
            for name,mask in [('all',torch.ones_like(eligible)),('1-19',cohort<=19),('20-99',(cohort>=20)&(cohort<=99)),('100-499',(cohort>=100)&(cohort<=499)),('500+',cohort>=500)]})
        for arm in ARMS: selections[arm].append(fit_heads(config,out,seed,arm,train,val,labels,support,device))
        del train,val; torch.cuda.empty_cache()
    means = {a:sum(r['val_macro_f1'] for r in v)/3 for a,v in selections.items()}
    chosen = max(('listwise','pairwise'),key=lambda a:(means[a],a=='listwise'))
    selection = {'chosen_ranking_arm':chosen,'val_macro_f1_mean':means,'per_seed':selections,
                 'test_used_for_selection':False,'control_is_matched_warm_start':True}
    seal(out,selection)
    # Export only the chosen ranking family's val/test score tables for the combined job.
    for seed in SEEDS:
        val = split_data(config,out,scratch,seed,'val',rows,proof,device,native)
        table = arm_table(config,out,seed,chosen,val,device)
        save_table(out/f'seed_{seed}/handoff/val',table,table_spec(config,seed,'val',val['records'],'selected_ranking'))
        del val,table; torch.cuda.empty_cache()
    results = {a:[] for a in ARMS}
    for seed in SEEDS:
        assert_sealed(out)
        data = split_data(config,out,scratch,seed,'test',rows,proof,device,native)
        old = load_handoff(config,seed,'test',rows,device)
        replay = verify_replay(lock_candidates(data['table']['scores'],data['global']),data['records'],
            Path(config['uniform_run'])/f'seed_{seed}/uniform_dense/test',labels,support)
        if not torch.equal(old['order'],data['table']['order']) or not torch.allclose(old['scores'],data['table']['scores'],atol=.003,rtol=0):
            raise ValueError('Adaptive and ranking controls differ')
        atomic_json(out/f'seed_{seed}/baseline6572_replay.json',replay)
        predictions = {}
        for arm in ARMS:
            table = arm_table(config,out,seed,arm,data,device)
            sizes = torch.full_like(data['y'],5); ids,scores = rank_candidates(table['scores'],table['order'],sizes)
            metric = rank_report(ids,data['y'],labels,support)[0]
            metric.update(manifest_sha256=MANIFEST,seed=seed,split='test',variant=arm,test_used_for_selection=False)
            atomic_json(out/f'seed_{seed}/{arm}/test/metrics.json',metric); results[arm].append(metric)
            predictions[arm] = ids.cpu().numpy().astype(np.uint8)
            if arm == chosen:
                save_table(out/f'seed_{seed}/handoff/test',table,table_spec(config,seed,'test',data['records'],'selected_ranking'))
                evaluate(out/f'seed_{seed}/validation_selected/test',ids,scores,data['y'],data['records'],labels,support,MANIFEST,seed)
        p = out/f'seed_{seed}/all_variants_predictions.npz'
        with p.open('wb') as f: np.savez_compressed(f,**predictions)
        atomic_json(out/f'seed_{seed}/prediction_index.json',{'sha256':file_sha256(p),'labels':labels,
                    'paths_sha256':canonical_hash([r['relative_path'] for r in data['records']])})
        del data,old,table; torch.cuda.empty_cache()
    return {'selection':selection,'results':[summarize_results(a,v) for a,v in results.items()]}


def combined_run(config,out,rows,labels,support,device):
    val = {s:load_handoff(config,s,'val',rows,device,'ranking','selected_ranking') for s in SEEDS}
    vy = {s:targets_rows(rows,'val',device)[0] for s in SEEDS}
    selection = select_policies(val,vy,labels,support)
    selection['ranking_selection_sha256'] = file_sha256(Path(config['output_root'])/'ranking/selection_sealed_before_test.json')
    seal(out,selection); del val
    tables = {s:load_handoff(config,s,'test',rows,device,'ranking','selected_ranking') for s in SEEDS}
    for seed,table in tables.items():
        y,records = targets_rows(rows,'test',device)
        # Exact ranking-only B0 replay before trying wider candidate pools.
        ids,scores = rank_candidates(table['scores'],table['order'],torch.full_like(y,5))
        # verify_replay consumes full score matrices; lock to the stored global pool.
        locked = torch.full_like(table['scores'],-1e6).scatter(1,ids,scores)
        replay = verify_replay(locked,records,Path(config['output_root'])/f'ranking/seed_{seed}/validation_selected/test',labels,support)
        atomic_json(out/f'seed_{seed}/ranking_only_replay.json',replay)
    assert_sealed(out)
    return {'selection':selection,'results':list(export_policies(config,out,tables,rows,labels,support,selection,'selected_ranking').values())}


def run(config,mode,scratch):
    root = Path(config['root']).resolve(); out = Path(config['output_root'])/mode
    for name in ['base_run','uniform_run','prepared','models_root','output_root']:
        if not Path(config[name]).resolve().is_relative_to(root): raise ValueError('Path outside project')
    for original in [Path(config['base_run']).resolve(),Path(config['uniform_run']).resolve()]:
        if out.resolve().is_relative_to(original) or original.is_relative_to(out.resolve()):
            raise ValueError('Output overlaps protected inputs')
    labels,rows,support,_ = verify_split(Path(config['prepared']))
    config = dict(config,labels=labels)
    proof = verify_base(config,rows,labels); uproof = verify_uniform(config,labels)
    if (out/'complete.json').exists(): return load_json(out/'complete.json')
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'experiment.json',{'version':VERSION,'mode':mode,'config':config,
        'encoder_frozen':True,'base_and_uniform_unchanged':True,'test_used_for_selection':False,
        'selection':'All three validation seeds sealed before test',
        'candidate_pools':'Global Top5/10/20/all124; adaptive global prefixes',
        'ranking_candidates':'Frozen global Top5; never add ground truth',
        'adaptive_is_heuristic':True,'conformal_coverage_guarantee':False})
    if mode == 'combined':
        if torch.cuda.is_available(): raise RuntimeError('Combined scoring job must be CPU-only')
        torch.set_num_threads(4); device=torch.device('cpu')
        result = combined_run(config,out,rows,labels,support,device)
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('Use exactly one Slurm-allocated MIG GPU')
        torch.set_num_threads(2); device=torch.device('cuda')
        native = download_model('streetclip',Path(config['models_root']))
        function = adaptive_run if mode=='adaptive' else ranking_run
        result = function(config,out,scratch,labels,rows,support,proof,device,native)
    save_csv(out/'test_mean_std.csv',result['results'],list(result['results'][0]))
    if verify_base(config,rows,labels)!=proof or verify_uniform(config,labels)!=uproof:
        raise ValueError('Protected old inputs changed')
    done = {'version':VERSION,'mode':mode,**result,'all_three_seeds_complete':True,
            'old_inputs_unchanged':True,'encoder_retraining':False,'test_used_for_selection':False}
    atomic_json(out/'complete.json',done)
    print(json.dumps({'stage':'candidate_study_complete',**done}),flush=True)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--mode',choices=MODES,required=True); parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args(); config=load_json(args.config)
    if args.verify_only:
        labels,rows,_,_=verify_split(Path(config['prepared']))
        print(json.dumps({'base_verified':verify_base(config,rows,labels),'uniform_verified':verify_uniform(config,labels),'cpu_only':True}))
        return
    def terminate(signum,frame): raise SystemExit(124)
    signal.signal(signal.SIGTERM,terminate)
    scratch=Path(os.environ.get('SLURM_TMPDIR') or '/tmp').resolve()
    if scratch.is_relative_to(Path(config['root']).resolve()): scratch=Path('/tmp')
    if shutil.disk_usage(scratch).free < 3*1024**3: raise OSError('Need 3 GiB node-local scratch')
    with tempfile.TemporaryDirectory(prefix='phuc_candidates_'+os.environ.get('SLURM_JOB_ID','cpu')+'_',dir=scratch) as p:
        run(config,args.mode,Path(p))


if __name__=='__main__': main()
