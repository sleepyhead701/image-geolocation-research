"""Corrected CLAHE pair: trained-only component selection, separate zero-weight fallback."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, save_csv
from .cache import canonical_hash
from .durable_json import atomic_json as _atomic_json
from .foundation_backbones import download_model
from .foundation_train import CountryHead
from .fulltrain_dense_study import (SEEDS, base_scores, dense_tensor, load_heads,
    make_encoder, split_features, verify_base)
from .geobench_train import MANIFEST, verify_split
from .lt_soups_math import atomic_checkpoint
from .streetclip_adapt import encode_train
from .streetclip_clahe import CLAHE, build_clahe_cache
from .streetclip_extensions import summarize_results
from .streetclip_lora_rerank import verify_replay
from .trained_clahe_head import fit_reranker, load_trained_head, verify_trained_checkpoint
from .streetclip_rerank import WEIGHTS, evaluate, local_scores, rank_report, rerank

VERSION = 'fulltrain6529-clahe-trained-component-v2'
MODES = ('clahe', 'uniform_clahe')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, value)


def verify_uniform(config, labels):
    directory = Path(config['uniform_run'])
    done = load_json(directory/'complete.json')
    if not done.get('all_three_seeds_complete') or done.get('mode') != 'uniform_dense':
        raise ValueError('Require the completed three-seed uniform experiment')
    proof = {}
    for seed in SEEDS:
        expected = config['expected_uniform'][str(seed)]
        proof[str(seed)] = {}
        for relative, wanted in expected.items():
            p = directory/f'seed_{seed}'/relative
            if not p.resolve().is_relative_to((directory/f'seed_{seed}').resolve()):
                raise ValueError('Invalid uniform input path')
            actual = file_sha256(p)
            if actual != wanted['sha256'] or p.stat().st_size != wanted['bytes']:
                raise ValueError('Existing uniform input changed: '+str(p))
            proof[str(seed)][relative] = actual
        state = torch.load(directory/f'seed_{seed}/inference.pt', map_location='cpu', weights_only=True)
        base_sha = config['expected_inputs'][str(seed)]['inference.pt']
        if state['seed'] != seed or state['labels'] != labels or state['base_sha256'] != base_sha:
            raise ValueError('Uniform head belongs to a different base encoder')
        if state['weight'] not in WEIGHTS or state['mode'] != 'uniform_dense':
            raise ValueError('Unexpected frozen uniform recipe')
    return proof


def load_uniform(config, seed, device):
    state = torch.load(Path(config['uniform_run'])/f'seed_{seed}/inference.pt',
                       map_location='cpu', weights_only=True)
    head = CountryHead(768, len(state['labels'])).to(device)
    head.load_state_dict(state['auxiliary_head'])
    return head.eval().requires_grad_(False), state


def fuse(base, clahe, uniform, clahe_weight, uniform_weight):
    """Only reorders the unchanged global Top-5 candidate set."""
    scores, ids = base.topk(5, dim=1)
    scores = scores + clahe_weight*clahe.gather(1, ids) + uniform_weight*uniform.gather(1, ids)
    order = scores.argsort(dim=1, descending=True, stable=True)
    return ids.gather(1, order), scores.gather(1, order)


@torch.no_grad()
def select_fusion(base, clahe, uniform, targets, labels, support):
    """A fixed 7x7 validation grid; prefer simpler candidates on exact ties."""
    best = None
    for a in WEIGHTS:
        for b in WEIGHTS:
            ids, _ = fuse(base, clahe, uniform, a, b)
            metric = rank_report(ids, targets, labels, support)[0]
            rank = (metric['macro_f1_supported'], metric['top1_accuracy'],
                    -int(a > 0)-int(b > 0), -a-b, -a, -b)
            if best is None or rank > best:
                best = rank
                chosen = {'clahe_weight': a, 'uniform_weight': b,
                          'val_macro_f1': rank[0], 'val_top1': rank[1],
                          'test_used_for_selection': False}
    return chosen


def score_spec(rows, seed, split, base_sha, head_sha):
    return {'version': VERSION, 'seed': seed, 'split': split,
            'paths_sha256': canonical_hash([r['relative_path'] for r in rows]),
            'base_checkpoint_sha256': base_sha, 'clahe_head_sha256': head_sha,
            'manifest_sha256': MANIFEST, 'shape': [len(rows), 124], 'dtype': 'float32'}


def save_scores(directory, scores, spec):
    directory.mkdir(parents=True, exist_ok=True)
    values = scores.detach().float().cpu().numpy()
    if list(values.shape) != spec['shape'] or not np.isfinite(values).all():
        raise ValueError('Invalid CLAHE class scores')
    temporary = directory/'scores.npy.tmp'
    with temporary.open('wb') as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(directory/'scores.npy')
    atomic_json(directory/'complete.json', {'spec': spec, 'sha256': file_sha256(directory/'scores.npy')})


def read_scores(directory, expected, device):
    meta = load_json(directory/'complete.json')
    p = directory/'scores.npy'
    if meta['spec'] != expected or file_sha256(p) != meta['sha256']:
        raise ValueError('CLAHE score provenance or bytes changed')
    values = np.load(p, allow_pickle=False)
    if list(values.shape) != expected['shape'] or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('Invalid stored CLAHE scores')
    return torch.from_numpy(values).to(device)


def clahe_features(config, output, scratch, seed, split, rows, model, processor, device, proof):
    selected = [r for r in rows if r['split'] == split]
    provenance = {'seed': seed, 'split': split, 'manifest_sha256': MANIFEST,
                  'checkpoint_sha256': proof[str(seed)]['inference.pt'],
                  'source_snapshot_sha256': config['source_snapshot_sha256']}
    directory = scratch/f'seed_{seed}/clahe/{split}'
    image_rows = [{k: r[k] for k in ('relative_path', 'sha256')} for r in selected]
    meta = build_clahe_cache(directory, image_rows, Path(config['root'])/'data/compressed_dataset',
        model, processor, device, provenance, workers=config['workers'], batch_size=config['batch_size'])
    atomic_json(output/f'seed_{seed}/feature_manifests/{split}.json',
                dict(meta, storage='Node-local temporary float32; retained hashes only'))
    return torch.from_numpy(np.load(directory/'crops.npy', mmap_mode='r').copy()).to(device)


@torch.no_grad()
def forward_check(config, seed, rows, model, processor, head, device):
    from .foundation_cache import RawImages
    selected = [r for r in rows if r['split'] == 'val'][:8]
    images = [RawImages(Path(config['root'])/'data/compressed_dataset', [r])[0][0] for r in selected]
    fresh = encode_train(images, model, processor, device, (672, 294)).float()
    indices = [i for i, r in enumerate(rows) if r['split'] == 'val'][:8]
    old = torch.from_numpy(np.load(Path(config['base_run'])/f'seed_{seed}/features/global.npy',
                                  mmap_mode='r')[indices].copy()).to(device)
    difference = float((head(fresh)-head(old)).abs().max())
    if difference > .03 or not bool(torch.all((fresh*old).sum(1) > .999)):
        raise ValueError('CLAHE encoder differs from the frozen full-train encoder')
    return {'validation_images': 8, 'max_logit_difference': difference, 'matches_base': True}


def new_head(directory, device):
    return load_trained_head(directory/'auxiliary', device)


def clahe_run(config, output, scratch, labels, rows, support, proof, device, native):
    base = Path(config['base_run'])
    for seed in SEEDS:
        head, local, state = load_heads(base, seed, labels, device)
        model, processor = make_encoder(config, state, native, device)
        atomic_json(output/f'seed_{seed}/encoder_forward_check.json',
                    forward_check(config, seed, rows, model, processor, head, device))
        x = clahe_features(config, output, scratch, seed, 'train', rows, model, processor, device, proof)
        vx = clahe_features(config, output, scratch, seed, 'val', rows, model, processor, device, proof)
        del model, processor; torch.cuda.empty_cache()
        full, _, _, y, _ = base_scores(base, seed, 'train', rows, head, local, state, device)
        _, locked, _, vy, val_rows = base_scores(base, seed, 'val', rows, head, local, state, device)
        chosen = fit_reranker(output/f'seed_{seed}/auxiliary', seed, (x, y, full), (vx, vy, locked),
            labels, support, device, {'version': VERSION, 'base_sha256': proof[str(seed)]['inference.pt'], 'clahe': CLAHE})
        atomic_json(output/f'seed_{seed}/selection_sealed_before_test.json', chosen)
        auxiliary = new_head(output/f'seed_{seed}', device)
        with torch.no_grad(): values = local_scores(auxiliary, vx, 'classwise')
        save_scores(output/f'seed_{seed}/class_scores/val', values,
            score_spec(val_rows, seed, 'val', proof[str(seed)]['inference.pt'], chosen['checkpoint_sha256']))
        del head, local, state, auxiliary, x, vx, full, locked, y, vy, values
        torch.cuda.empty_cache()
    seals = {str(s): file_sha256(output/f'seed_{s}/selection_sealed_before_test.json') for s in SEEDS}
    atomic_json(output/'all_seeds_sealed_before_test.json', {'seals': seals, 'test_used_for_selection': False})
    results = {'baseline_fulltrain6529': [], 'fulltrain_clahe': [], 'trained_clahe_nonzero_validation': []}
    for seed in SEEDS:
        directory = output/f'seed_{seed}'
        head, local, state = load_heads(base, seed, labels, device)
        model, processor = make_encoder(config, state, native, device)
        x = clahe_features(config, output, scratch, seed, 'test', rows, model, processor, device, proof)
        del model, processor; torch.cuda.empty_cache()
        _, locked, global_logits, y, records = base_scores(base, seed, 'test', rows, head, local, state, device)
        replay = verify_replay(locked, records, base/f'seed_{seed}/ltsoups_rerank/test', labels, support)
        chosen = load_json(directory/'selection_sealed_before_test.json')
        if file_sha256(directory/'auxiliary/best.pt') != chosen['checkpoint_sha256']:
            raise ValueError('CLAHE head changed after validation')
        auxiliary = new_head(directory, device)
        with torch.no_grad():
            values = local_scores(auxiliary, x, 'classwise')
            ids, scores = rerank(locked, values, chosen['weight'])
        assert_candidates(ids, global_logits)
        save_scores(directory/'class_scores/test', values,
            score_spec(records, seed, 'test', proof[str(seed)]['inference.pt'], chosen['checkpoint_sha256']))
        metric = evaluate(directory/'clahe/test', ids, scores, y, records, labels, support, MANIFEST, seed)
        results['baseline_fulltrain6529'].append(load_json(base/f'seed_{seed}/ltsoups_rerank/test/metrics.json'))
        results['fulltrain_clahe'].append(metric)
        diagnostic_ids, diagnostic_scores = rerank(locked, values, chosen['best_positive_weight'])
        results['trained_clahe_nonzero_validation'].append(evaluate(directory/'clahe_trained_nonzero/test',
            diagnostic_ids, diagnostic_scores, y, records, labels, support, MANIFEST, seed))
        atomic_json(directory/'baseline_replay.json', replay)
        atomic_checkpoint(directory/'inference.pt', {'version': VERSION, 'seed': seed, 'mode': 'clahe',
            'base_checkpoint': str(base/f'seed_{seed}/inference.pt'), 'base_sha256': proof[str(seed)]['inference.pt'],
            'clahe_head': {k: v.cpu() for k, v in auxiliary.state_dict().items()},
            'clahe': CLAHE, 'weight': chosen['weight'], 'clahe_head_epoch': chosen['epoch'],
            'clahe_training_steps': chosen['head_training_steps'], 'labels': labels, 'candidate_pool': 'base_global_top5'})
        del head, local, state, auxiliary, x, values, locked, global_logits, y, ids, scores
        torch.cuda.empty_cache()
    return results


def assert_candidates(ids, global_logits):
    if not torch.equal(ids.sort(1).values, global_logits.topk(5, 1).indices.sort(1).values):
        raise ValueError('The frozen global Top5 candidate set changed')


def uniform_clahe_run(config, output, scratch, labels, rows, support, proof, device, native):
    base = Path(config['base_run']); previous = Path(config['output_root'])/'clahe'
    done = load_json(previous/'complete.json')
    if not done.get('all_three_seeds_complete') or not done.get('old_inputs_unchanged'):
        raise ValueError('Complete the CLAHE stage first')
    protected = {str(p.relative_to(previous)): file_sha256(p) for p in previous.rglob('*') if p.is_file()}
    for seed in SEEDS:
        head, local, state = load_heads(base, seed, labels, device)
        uniform, uniform_state = load_uniform(config, seed, device)
        model, processor = make_encoder(config, state, native, device)
        split_features(config, output, scratch, seed, 'val', rows, model, processor, head, device, proof, 'uniform_dense')
        del model, processor; torch.cuda.empty_cache()
        _, locked, _, y, records = base_scores(base, seed, 'val', rows, head, local, state, device)
        chosen = load_json(previous/f'seed_{seed}/selection_sealed_before_test.json')
        trained_info = verify_trained_checkpoint(previous/f'seed_{seed}/auxiliary')
        if trained_info['checkpoint_sha256'] != chosen['checkpoint_sha256'] or chosen['epoch'] < 1 or trained_info['seed'] != seed:
            raise ValueError('Fusion requires a trained CLAHE component, never an epoch-zero fallback')
        c = read_scores(previous/f'seed_{seed}/class_scores/val',
            score_spec(records, seed, 'val', proof[str(seed)]['inference.pt'], chosen['checkpoint_sha256']), device)
        x = dense_tensor(scratch, seed, 'val', device)
        with torch.no_grad(): u = local_scores(uniform, x, 'classwise')
        selection = select_fusion(locked, c, u, y, labels, support)
        selection.update(seed=seed, uniform_head_sha256=config['expected_uniform'][str(seed)]['inference.pt']['sha256'],
                         clahe_head_sha256=chosen['checkpoint_sha256'],
                         original_uniform_weight=uniform_state['weight'], original_clahe_weight=chosen['weight'],
                         clahe_head_epoch=trained_info['head_epoch'], clahe_training_steps=trained_info['training_steps'])
        atomic_json(output/f'seed_{seed}/selection_sealed_before_test.json', selection)
        print(json.dumps({'stage': 'validation_fusion_selected', **selection}), flush=True)
        del head, local, state, uniform, locked, y, c, x, u
        torch.cuda.empty_cache()
    seals = {str(s): file_sha256(output/f'seed_{s}/selection_sealed_before_test.json') for s in SEEDS}
    atomic_json(output/'all_seeds_sealed_before_test.json', {'seals': seals, 'test_used_for_selection': False})
    results = {k: [] for k in ['baseline_fulltrain6529', 'fulltrain_uniform_dense', 'fulltrain_clahe', 'fulltrain_uniform_clahe']}
    for seed in SEEDS:
        head, local, state = load_heads(base, seed, labels, device)
        uniform, uniform_state = load_uniform(config, seed, device)
        model, processor = make_encoder(config, state, native, device)
        split_features(config, output, scratch, seed, 'test', rows, model, processor, head, device, proof, 'uniform_dense')
        del model, processor; torch.cuda.empty_cache()
        _, locked, global_logits, y, records = base_scores(base, seed, 'test', rows, head, local, state, device)
        chosen = load_json(previous/f'seed_{seed}/selection_sealed_before_test.json')
        trained_info = verify_trained_checkpoint(previous/f'seed_{seed}/auxiliary')
        if trained_info['checkpoint_sha256'] != chosen['checkpoint_sha256'] or chosen['epoch'] < 1 or trained_info['seed'] != seed:
            raise ValueError('Fusion requires a trained CLAHE component, never an epoch-zero fallback')
        c = read_scores(previous/f'seed_{seed}/class_scores/test',
            score_spec(records, seed, 'test', proof[str(seed)]['inference.pt'], chosen['checkpoint_sha256']), device)
        x = dense_tensor(scratch, seed, 'test', device)
        with torch.no_grad(): u = local_scores(uniform, x, 'classwise')
        replays = {'baseline': verify_replay(locked, records, base/f'seed_{seed}/ltsoups_rerank/test', labels, support),
            'uniform': verify_replay(locked+uniform_state['weight']*u, records,
                Path(config['uniform_run'])/f'seed_{seed}/uniform_dense/test', labels, support),
            'clahe': verify_replay(locked+chosen['weight']*c, records,
                previous/f'seed_{seed}/clahe/test', labels, support)}
        selection = load_json(output/f'seed_{seed}/selection_sealed_before_test.json')
        ids, scores = fuse(locked, c, u, selection['clahe_weight'], selection['uniform_weight'])
        assert_candidates(ids, global_logits)
        metric = evaluate(output/f'seed_{seed}/uniform_clahe/test', ids, scores, y, records, labels, support, MANIFEST, seed)
        for variant, p in [('baseline_fulltrain6529', base/f'seed_{seed}/ltsoups_rerank/test/metrics.json'),
                           ('fulltrain_uniform_dense', Path(config['uniform_run'])/f'seed_{seed}/uniform_dense/test/metrics.json'),
                           ('fulltrain_clahe', previous/f'seed_{seed}/clahe/test/metrics.json')]:
            results[variant].append(load_json(p))
        results['fulltrain_uniform_clahe'].append(metric)
        atomic_json(output/f'seed_{seed}/reference_replays.json', replays)
        clahe_state = torch.load(previous/f'seed_{seed}/inference.pt', map_location='cpu', weights_only=True)
        atomic_checkpoint(output/f'seed_{seed}/inference.pt', {'version': VERSION, 'mode': 'uniform_clahe', 'seed': seed,
            'base_checkpoint': str(base/f'seed_{seed}/inference.pt'), 'base_sha256': proof[str(seed)]['inference.pt'],
            'clahe_head': clahe_state['clahe_head'], 'uniform_head': uniform_state['auxiliary_head'],
            'clahe': CLAHE, 'clahe_weight': selection['clahe_weight'], 'uniform_weight': selection['uniform_weight'],
            'clahe_head_epoch': selection['clahe_head_epoch'], 'clahe_training_steps': selection['clahe_training_steps'],
            'labels': labels, 'candidate_pool': 'base_global_top5'})
        del head, local, state, uniform, locked, global_logits, y, c, x, u, ids, scores, clahe_state
        torch.cuda.empty_cache()
    if protected != {str(p.relative_to(previous)): file_sha256(p) for p in previous.rglob('*') if p.is_file()}:
        raise ValueError('The completed CLAHE stage changed during fusion')
    return results


def run(config, mode, scratch):
    root = Path(config['root']).resolve(); base = Path(config['base_run']).resolve()
    output = Path(config['output_root'])/mode
    for name in ['base_run', 'uniform_run', 'output_root', 'prepared', 'models_root']:
        if not Path(config[name]).resolve().is_relative_to(root): raise ValueError('Path outside project')
    if output.resolve().is_relative_to(base) or base.is_relative_to(output.resolve()):
        raise ValueError('Use a separate new output')
    labels, rows, support, _ = verify_split(Path(config['prepared']))
    proof = verify_base(config, rows, labels); uniform_proof = verify_uniform(config, labels)
    if (output/'complete.json').exists(): return load_json(output/'complete.json')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Use exactly one Slurm-allocated MIG GPU')
    torch.set_num_threads(2); device = torch.device('cuda')
    plan = {'version': VERSION, 'mode': mode, 'config': config, 'clahe': CLAHE,
            'baseline_retraining': False, 'encoder_frozen': True, 'original_heads_frozen': True,
            'new_training': 'CLAHE auxiliary head only, 60 epochs' if mode == 'clahe' else 'No training; reuse both auxiliary heads',
            'fusion': 'Original full-train scores + a*CLAHE scores + b*uniform scores; original global Top5 locked',
            'validation_grid': list(WEIGHTS), 'all_three_seeds_sealed_before_test': True,
            'component_selection': 'Trained epochs only; positive-weight validation selection; independent lambda0 deployment fallback'}
    if (output/'experiment.json').exists() and load_json(output/'experiment.json') != plan:
        raise ValueError('Experiment changed')
    atomic_json(output/'experiment.json', plan)
    native = download_model('streetclip', Path(config['models_root']))
    function = clahe_run if mode == 'clahe' else uniform_clahe_run
    results = function(config, output, scratch, labels, rows, support, proof, device, native)
    summary = [summarize_results(k, v) for k, v in results.items()]
    save_csv(output/'test_mean_std.csv', summary, list(summary[0]))
    if verify_base(config, rows, labels) != proof or verify_uniform(config, labels) != uniform_proof:
        raise ValueError('An old protected input changed')
    component_root = output if mode == 'clahe' else Path(config['output_root'])/'clahe'
    trained_proof = {str(seed): verify_trained_checkpoint(component_root/f'seed_{seed}/auxiliary') for seed in SEEDS}
    done = {'version': VERSION, 'mode': mode, 'results': summary, 'all_three_seeds_complete': True,
            'all_clahe_components_trained': True, 'trained_component_proof': trained_proof,
            'old_inputs_unchanged': True, 'baseline_retraining': False, 'test_used_for_selection': False}
    atomic_json(output/'complete.json', done)
    print(json.dumps({'stage': 'fulltrain_clahe_complete', **done}), flush=True)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(); config = load_json(args.config)
    if args.verify_only:
        labels, rows, _, _ = verify_split(Path(config['prepared']))
        print(json.dumps({'base_verified': verify_base(config, rows, labels),
                          'uniform_verified': verify_uniform(config, labels), 'cpu_only': True}))
        return
    def terminate(signum, frame): raise SystemExit(124)
    signal.signal(signal.SIGTERM, terminate)
    scratch = Path(os.environ.get('SLURM_TMPDIR') or '/tmp').resolve()
    if scratch.is_relative_to(Path(config['root']).resolve()): scratch = Path('/tmp')
    if shutil.disk_usage(scratch).free < 3*1024**3: raise OSError('Need 3 GiB node-local temporary space')
    with tempfile.TemporaryDirectory(prefix='phuc_clahe_'+os.environ.get('SLURM_JOB_ID', 'local')+'_', dir=scratch) as path:
        run(config, args.mode, Path(path))


if __name__ == '__main__': main()
