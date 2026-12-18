"""Matched global/local and crop-removal experiments on Vietnam and Thailand."""

import argparse
from datetime import datetime
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, save_csv
from .discriminative_local import lme
from .discriminative_local_study import atomic_json, load_split, records_for, verify_inputs
from .fulltrain_dense_study import load_heads
from .geobench_train import MANIFEST, verify_split


COUNTRIES = ('Vietnam', 'Thailand')
CROPS = ('top_left', 'top_right', 'bottom_left', 'bottom_right')
VIEWS = ('top10', 'forced_pair', 'top10_with_dense')
DROPS = {k: tuple(combinations(range(4), k)) for k in (1, 2)}
STRATEGIES = ('high_pooling_weight', 'low_pooling_weight', 'uniform_all_subsets')


def softmax(scores, axis):
    exp = np.exp(scores - np.max(scores, axis=axis, keepdims=True))
    return exp / exp.sum(axis=axis, keepdims=True)


def paired_counts(before, after):
    both = int((before & after).sum())
    fixed = int((~before & after).sum())
    harmed = int((before & ~after).sum())
    discordant = fixed + harmed
    tail = sum(comb(discordant, k) for k in range(min(fixed, harmed) + 1))
    return {'images':len(before), 'both_correct':both, 'both_wrong':int((~before & ~after).sum()),
            'wrong_to_correct':fixed, 'correct_to_wrong':harmed, 'net_correct':fixed-harmed,
            'before_accuracy':float(before.mean()) if len(before) else None,
            'after_accuracy':float(after.mean()) if len(after) else None,
            'mcnemar_exact_two_sided_p':min(1., 2 * tail / (2 ** discordant)) if len(before) else None}


def summary(values):
    values = values[np.isfinite(values)]
    if not len(values):
        return {'images':0,'mean':None,'median':None,'decreased':0,'unchanged':0,'increased':0}
    tol = 1e-8
    return {'images':len(values), 'mean':float(values.mean()), 'median':float(np.median(values)),
            'decreased':int((values < -tol).sum()), 'increased':int((values > tol).sum()),
            'unchanged':int((np.abs(values) <= tol).sum())}


def stratified_image_ci(values, targets, pair, draws=10000):
    """Bootstrap whole images with three seed effects already averaged per image."""
    rng = np.random.default_rng(7184)
    means = []
    for label in pair:
        group = values[(targets == label) & np.isfinite(values)]
        if len(group) < 2:
            return None
        means.append(group[rng.integers(len(group), size=(draws, len(group)))].mean(1))
    sizes = [int(((targets == label) & np.isfinite(values)).sum()) for label in pair]
    pooled = (sizes[0] * means[0] + sizes[1] * means[1]) / sum(sizes)
    return {'micro_percentile_ci95':np.quantile(pooled, [.025,.975]).tolist(),
            'balanced_percentile_ci95':np.quantile((means[0]+means[1])/2, [.025,.975]).tolist(),
            'images_per_country':sizes, 'draws':draws,
            'note':'Descriptive intervals conditional on these held-out images; two Vietnam test images give very weak coverage.'}


def removal_analysis(base, raw, candidates, targets, local_weight, original_full=None):
    """Choose removal from pre-drop, label-free pooling mass of the E2 winner."""
    if raw.shape != (len(base),4,base.shape[1]) or candidates.shape != base.shape:
        raise ValueError('Expected four crop logits and the same candidate pool for all conditions')
    ix = np.arange(len(base))
    full = base + local_weight*lme(raw) if original_full is None else original_full
    winner_order = np.argsort(-full, axis=1, kind='stable')
    winner, rival = winner_order[:,:2].T
    primary = softmax(raw[ix,:,winner], axis=1)
    rival_mass = softmax(raw[ix,:,rival], axis=1)
    high = np.argsort(-primary, axis=1, kind='stable')
    low = high[:,::-1]
    matches = candidates == targets[:,None]
    covered = matches.any(1)
    gt = matches.argmax(1)

    def measures(scores):
        prob = softmax(scores, axis=1)
        pred = candidates[ix,scores.argmax(1)]
        gt_competitor = np.where(matches, -np.inf, scores).max(1)
        return {'prediction':pred, 'correct':pred==targets, 'winner_prob':prob[ix,winner],
                'winner_margin':scores[ix,winner]-scores[ix,rival],
                'true_prob':np.where(covered,prob[ix,gt],np.nan),
                'true_margin':np.where(covered,scores[ix,gt]-gt_competitor,np.nan)}

    pruned = {}
    for k, subsets in DROPS.items():
        every = []
        for removed in subsets:
            kept = [r for r in range(4) if r not in removed]
            every.append(measures(base + local_weight*lme(raw[:,kept,:])))
        lookup = {subset:i for i,subset in enumerate(subsets)}
        settings = {}
        for name, order in zip(STRATEGIES[:2], (high,low)):
            chosen = [lookup[tuple(sorted(row[:k]))] for row in order]
            settings[name] = {key:np.stack([x[key] for x in every],axis=1)[ix,chosen] for key in every[0]}
            settings[name]['removed'] = order[:,:k]
        settings[STRATEGIES[2]] = {key:np.stack([x[key] for x in every],axis=1).mean(1)
                                  for key in every[0] if key!='prediction'}
        pruned[k] = (settings, every)
    return measures(base), measures(full), pruned, {'winner':candidates[ix,winner], 'rival':candidates[ix,rival],
                                                  'covered':covered,'winner_pooling_mass':primary,'rival_pooling_mass':rival_mass}


@torch.no_grad()
def build_views(config, seed, split, labels, rows, pair):
    data = load_split(config, seed, split, labels, rows)
    mask = np.isin(data['y'], pair)
    if set(data['y'][mask]) != set(pair):
        raise ValueError(f'Both countries must have supported images in {split}')
    paths = [r['relative_path'] for r, use in zip(data['records'], mask) if use]
    indices = np.asarray(records_for(rows,split)[0])[mask]
    folder = Path(config['base_run'])/f'seed_{seed}/features'
    gx = torch.from_numpy(np.load(folder/'global.npy',mmap_mode='r')[indices].copy())
    cx = torch.from_numpy(np.load(folder/'crops.npy',mmap_mode='r')[indices].copy())
    head, local, _ = load_heads(Path(config['base_run']),seed,labels,torch.device('cpu'))
    g_pair = head(gx).numpy()[:,pair].astype(np.float64)
    z_pair = local(cx.flatten(0,1)).reshape(len(cx),4,len(labels)).numpy()[:,:,pair].astype(np.float64)
    candidates = data['candidates'][mask]
    gx = data['global'][mask]
    raw = data['logits'][mask]
    for side, cid in enumerate(pair):
        row, col = np.where(candidates==cid)
        if not (np.allclose(g_pair[row,side],gx[row,col],atol=1e-5,rtol=0) and
                np.allclose(z_pair[row,:,side],raw[row,:,col],atol=1e-5,rtol=0)):
            raise ValueError('Binary logits fail reconciliation with the same frozen 124-output heads')
    original = data['baseline'][mask]
    lam = data['base_lambda']
    views = {'top10':(gx,raw,candidates,None),
             'forced_pair':(g_pair,z_pair,np.broadcast_to(pair,(len(cx),2)),None),
             'top10_with_dense':(original-lam*data['old_lme'][mask],raw,candidates,original)}
    return views, lam, data['y'][mask], paths


def groups(targets, pair, full_correct):
    return {'all':np.ones(len(targets),dtype=bool), 'Vietnam':targets==pair[0], 'Thailand':targets==pair[1],
            'E2_correct':full_correct,'E2_wrong':~full_correct}


def per_view(base, raw, candidates, original, targets, pair, paths, labels, lam, seed, split, view):
    before, full, pruned, detail = removal_analysis(base,raw,candidates,targets,lam,original)
    cohorts = groups(targets,pair,full['correct'])
    cohorts['true_country_in_candidate_pool'] = detail['covered']
    cohorts['both_VN_TH_in_candidates'] = (candidates==pair[0]).any(1)&(candidates==pair[1]).any(1)
    changes = {k:paired_counts(before['correct'][m],full['correct'][m]) for k,m in cohorts.items()}
    changes['balanced_accuracy_change'] = sum(changes[k]['after_accuracy'] - changes[k]['before_accuracy'] for k in COUNTRIES)/2
    confusion = {phase:{country:{'Vietnam':int((m&(state['prediction']==pair[0])).sum()),
                                'Thailand':int((m&(state['prediction']==pair[1])).sum()),
                                'other':int((m&~np.isin(state['prediction'],pair)).sum())}
                          for country,m in ((k,cohorts[k]) for k in COUNTRIES)}
                 for phase,state in [('E1',before),('E2',full)]}
    records, ablations, contrasts = [], {}, {}
    keys = ('winner_prob','winner_margin','true_prob','true_margin')
    for k, (settings, all_subsets) in pruned.items():
        ablations[str(k)] = {}
        for condition, result in settings.items():
            per_group = {}
            for name,m in cohorts.items():
                entry = {'correctness_change':float((result['correct'][m]*1.-full['correct'][m]).mean()) if m.any() else None,
                         **{key+'_change':summary(result[key][m]-full[key][m]) for key in keys}}
                if condition != STRATEGIES[2]:
                    entry['transitions_vs_E2'] = paired_counts(full['correct'][m],result['correct'][m])
                per_group[name] = entry
            ablations[str(k)][condition] = per_group
        for control in STRATEGIES[1:]:
            for key in ('correct','true_prob','true_margin'):
                contrasts[f'drop{k}_high_minus_{control}_{key}'] = settings[STRATEGIES[0]][key]*1.-settings[control][key]
        for i, path in enumerate(paths):
            for subset, outcome in zip(DROPS[k],all_subsets):
                records.append({'split':split,'seed':seed,'view':view,'relative_path':path,
                    'true_country':labels[targets[i]],'E1':labels[before['prediction'][i]],'E2':labels[full['prediction'][i]],
                    'E2_runner_up':labels[detail['rival'][i]],'candidate_labels':'|'.join(labels[c] for c in candidates[i]),
                    'true_in_pool':bool(detail['covered'][i]),'n_removed':k,'removed':'+'.join(CROPS[r] for r in subset),
                    'selected_high':set(subset)==set(settings[STRATEGIES[0]]['removed'][i]),
                    'selected_low':set(subset)==set(settings[STRATEGIES[1]]['removed'][i]),
                    'prediction_after_removal':labels[outcome['prediction'][i]],
                    **{f'winner_pooling_mass_{r}':float(detail['winner_pooling_mass'][i,j]) for j,r in enumerate(CROPS)},
                    **{f'rival_pooling_mass_{r}':float(detail['rival_pooling_mass'][i,j]) for j,r in enumerate(CROPS)},
                    **{f'{key}_{phase}':float(state[key][i]) if np.isfinite(state[key][i]) else None
                       for key in keys for phase,state in [('E1',before),('E2',full),('after_removal',outcome)]}})
    contrasts['E2_minus_E1_correct'] = full['correct']*1.-before['correct']
    per_position = {CROPS[removed[0]]:{
        'transitions_vs_E2':paired_counts(full['correct'],outcome['correct']),
        'true_margin_change':summary(outcome['true_margin']-full['true_margin'])}
        for removed,outcome in zip(DROPS[1],pruned[1][1])}
    local_drops = np.stack([v['true_margin']-full['true_margin'] for v in pruned[1][1]],axis=1)
    both = (local_drops < -1e-8).any(1) & (local_drops > 1e-8).any(1)
    return {'E1_to_E2':changes,'confusion':confusion,'ablation':ablations,'single_crop_by_position':per_position,
            'images_with_helpful_and_noisy_crops':int(both.sum()),'lambda':lam}, records, contrasts


def run(config, validation_only=False):
    labels, rows, _, _ = verify_split(Path(config['prepared']))
    proof = verify_inputs(config,labels,rows)
    pair = [labels.index(country) for country in COUNTRIES]
    out = Path(config['output_root']).resolve()
    if not out.is_relative_to(Path(config['root']).resolve()/'runs'):
        raise ValueError('Use a dedicated run directory under the project')
    if validation_only:
        views, lam, y, paths = build_views(config,406,'val',labels,rows,pair)
        selected = views['top10']
        table, records, _ = per_view(*selected,y,pair,paths,labels,lam,406,'val','top10')
        assert len(records)==len(paths)*10 and table['E1_to_E2']['all']['images']==len(paths)
        return {'input_checks_passed':True,'verified_validation_images':len(paths),
                'validation_by_country':{k:int((y==i).sum()) for k,i in zip(COUNTRIES,pair)},
                'test_predictions_evaluated':False}

    params = {'manifest_sha256':MANIFEST,'seeds':config['seeds'],'countries':list(COUNTRIES),
              'frozen_coefficients':True,'validation_or_test_tuning':False,'test_is_primary':True,
              'primary_view':'top10: G versus G + lambda*L; candidate set frozen from G',
              'forced_pair':'Auxiliary binary task restricted to Vietnam/Thailand; includes both logits even outside global Top-10',
              'top10_with_dense':'Auxiliary current-production comparison; G+beta*D versus G+beta*D+lambda*L',
              'probability':'Softmax within the same candidate set; model score, without calibration',
              'ablation':'Presort by E2 predicted-class LME pooling mass; renormalize LME over the retained 3 or 2 crops',
              'crop_order_and_origins':[{'name':name,'left':x,'top':y,'extent':.65}
                                       for name,(x,y) in zip(CROPS,((0.,0.),(.35,0.),(0.,.35),(.35,.35)))],
              'uniform_control':'Expected outcomes over every equally likely subset, not predictions from averaged scores'}
    atomic_json(out/'protocol.json',params)

    all_results = {}
    for split in ('val','test'):
        all_results[split] = {view:{'per_seed':{}} for view in VIEWS}
        collected = {view:{} for view in VIEWS}
        reference = None
        for seed in config['seeds']:
            views, lam, targets, paths = build_views(config,seed,split,labels,rows,pair)
            if reference is None:
                reference = paths
            elif paths != reference:
                raise ValueError('Seeds must use the same images and manifest order')
            detailed = []
            for view,values in views.items():
                report, per_image, contrasts = per_view(*values,targets,pair,paths,labels,lam,seed,split,view)
                detailed.extend(per_image)
                all_results[split][view]['per_seed'][str(seed)] = report
                for key, array in contrasts.items():
                    collected[view].setdefault(key,[]).append(array)
            save_csv(out/f'{split}_seed_{seed}_crop_ablation.csv',detailed,list(detailed[0]))
        for view in VIEWS:
            group = all_results[split][view]
            group['seed_means_of_paired_contrasts'] = {}
            for key, arrays in collected[view].items():
                matrix = np.stack(arrays)
                eligible = np.isfinite(matrix).all(0)
                averaged = np.full(len(targets),np.nan)
                averaged[eligible] = matrix[:,eligible].mean(0)
                group['seed_means_of_paired_contrasts'][key] = {
                    'all':summary(averaged),
                    **{country:summary(averaged[targets==cid]) for country,cid in zip(COUNTRIES,pair)},
                    'image_cluster_bootstrap':stratified_image_ci(averaged,targets,pair) if split=='test' else None}
    if verify_inputs(config,labels,rows) != proof:
        raise ValueError('One of the frozen inputs changed during the job')
    done = {'completed_at':datetime.now().astimezone().isoformat(),'protocol':params,'results':all_results}
    atomic_json(out/'complete.json',done)
    return {'finished':True,'countries':list(COUNTRIES),'seeds':config['seeds'],'result':str(out/'complete.json')}


if __name__ == '__main__':
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--validation-only',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(run(load_json(args.config),args.validation_only)),flush=True)
