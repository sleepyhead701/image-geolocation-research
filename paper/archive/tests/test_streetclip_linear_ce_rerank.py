from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import geofusion.streetclip_linear_ce_rerank as task
from geobaseline.io import file_sha256, load_json
from geofusion.foundation_train import CountryHead, classifier_loss
from geofusion.residual_cache import atomic_json
from geofusion.streetclip_rerank import evaluate


torch.set_num_threads(1)


def test_tau_zero_is_exact_ce_for_loss_and_gradient():
    assert task.CE_HEAD == {'name': 'linear_ce', 'kind': 'linear', 'loss': 'ce', 'tau': 0.}
    assert task.CE_CONFIG['tau'] == 0. and task.CE_CONFIG['epochs'] == 60
    torch.manual_seed(406)
    a = torch.randn(12, 6, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    y = torch.arange(12) % 6
    counts = [10000, 1000, 100, 10, 2, 1]
    plain = F.cross_entropy(a, y)
    adjusted = classifier_loss(b, y, 'logit_adjusted', counts, task.CE_CONFIG['tau'])
    plain.backward()
    adjusted.backward()
    torch.testing.assert_close(plain, adjusted, rtol=0, atol=0)
    torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_ce_verification_passes_only_ce_heads_and_hashes_linear_reference(tmp_path, monkeypatch):
    calls = []
    proof = {'seeds': {str(seed): {} for seed in task.SEEDS}}

    def verified(*args, heads):
        calls.append(heads)
        return proof

    monkeypatch.setattr(task, 'verify_linear_inputs', verified)
    prior = tmp_path/'prior'
    for seed in task.SEEDS:
        path = prior/f'seed_{seed}/linear_la_classwise_rerank/test'
        path.mkdir(parents=True)
        atomic_json(path/'metrics.json', {'manifest_sha256': 'fixed', 'samples': 12, 'seed': seed})
        (path/'predictions.csv').write_text('verified reference\n')
    data = {'manifest_sha256': 'fixed', 'split_counts': {'test': 12}}
    result = task.verify_inputs(tmp_path, tmp_path, tmp_path, prior, [], [], data)
    assert calls == [[task.CE_HEAD]]
    assert result['seeds']['406']['linear_la_reference_sha256']['predictions.csv'] == file_sha256(
        prior/'seed_406/linear_la_classwise_rerank/test/predictions.csv')
    atomic_json(prior/'seed_407/linear_la_classwise_rerank/test/metrics.json',
                {'manifest_sha256': 'wrong', 'samples': 12, 'seed': 407})
    with pytest.raises(ValueError, match='another split'):
        task.verify_inputs(tmp_path, tmp_path, tmp_path, prior, [], [], data)


def test_three_seed_trial_seals_validation_then_replays_all_test_outputs(tmp_path, monkeypatch):
    labels = [str(i) for i in range(6)]
    support = [dict(label=label, train='4', unique_images='12' if i < 3 else '30')
               for i, label in enumerate(labels)]
    rows = [dict(relative_path=f'{split}_{i}.jpg', label_id=str(i % 6), label=labels[i % 6], split=split)
            for split, count in [('train', 24), ('val', 12), ('test', 12)] for i in range(count)]
    dataset = {'manifest_sha256': 'synthetic', 'split_counts': {'train': 24, 'val': 12, 'test': 12}}
    args = SimpleNamespace(linear=tmp_path/'linear', adapted=tmp_path/'adapted',
        lora_suite=tmp_path/'lora', prior_linear=tmp_path/'prior_linear', output=tmp_path/'new')
    heads, before, proof = {}, {}, {'seeds': {}}
    for seed in task.SEEDS:
        torch.manual_seed(seed)
        gx = F.normalize(torch.randn(len(rows), 8), dim=-1)
        crops = F.normalize(torch.randn(len(rows), 4, 8), dim=-1)
        head = CountryHead(8, len(labels), 'linear').eval().requires_grad_(False)
        heads[seed] = head
        before[seed] = {key: value.clone() for key, value in head.state_dict().items()}
        cache = args.adapted/f'features/seed_{seed}'
        cache.mkdir(parents=True)
        np.save(cache/'global.npy', gx.numpy())
        np.save(cache/'crops.npy', crops.numpy())
        atomic_json(cache/'paths.json', [r['relative_path'] for r in rows])
        source = args.linear/f'lora672/linear_ce/seed_{seed}'
        for split in ('val', 'test'):
            ids = [i for i, r in enumerate(rows) if r['split'] == split]
            records = [rows[i] for i in ids]
            base = head(gx[ids])
            top, scores = task.rerank(base, None, 0.)
            y = torch.tensor([int(r['label_id']) for r in records])
            evaluate(source/('validation' if split == 'val' else 'test'), top, scores,
                     y, records, labels, support, dataset['manifest_sha256'], seed)
            if split == 'test':
                for ref in (args.adapted/f'seed_{seed}/lora_classwise_rerank/test',
                            args.prior_linear/f'seed_{seed}/linear_la_classwise_rerank/test'):
                    evaluate(ref, top.flip(1), scores.flip(1), y, records, labels, support,
                             dataset['manifest_sha256'], seed)
        proof['seeds'][str(seed)] = {'cache_fingerprint': f'cache-{seed}',
                                   'global_heads': {'linear_ce': {'checkpoint_sha256': f'head-{seed}'}}}

    monkeypatch.setattr(task, 'verify_inputs', lambda *args: proof)
    monkeypatch.setattr(task, 'CE_CONFIG', dict(task.CE_CONFIG, epochs=2, batch_size=8))
    monkeypatch.setattr(task, 'load_global', lambda linear, name, seed, *args: (
        heads[seed], {}, linear/f'lora672/{name}/seed_{seed}'))
    split_cache = task.split_cache
    events = []

    def guard_test(cache, records, device, split):
        events.append(split)
        if split == 'test':
            selection = load_json(args.output/'selected_by_validation.json')
            assert not selection['test_used_for_selection']
            assert {r['seed'] for r in selection['per_seed']} == set(task.SEEDS)
            for seed in task.SEEDS:
                assert (args.output/f'local/seed_{seed}/training_complete.json').exists()
        return split_cache(cache, records, device, split)

    monkeypatch.setattr(task, 'split_cache', guard_test)
    complete = task.run_experiment(args, labels, rows, support, dataset, torch.device('cpu'))
    assert events == ['train', 'val'] * 3 + ['test'] * 3
    assert complete['local_head_training_runs'] == 3
    assert complete['original_inputs_unchanged'] and complete['top5_preserved']
    assert len(complete['comparison_five_metrics']) == 15
    by_name = {r['variant']: r for r in complete['results']}
    assert by_name[task.GLOBAL]['top5_accuracy_mean'] == by_name[task.RERANK]['top5_accuracy_mean']
    for seed in task.SEEDS:
        for key, value in heads[seed].state_dict().items():
            torch.testing.assert_close(value, before[seed][key], rtol=0, atol=0)
        last = torch.load(args.output/f'local/seed_{seed}/last.pt', weights_only=True)
        assert last['epoch'] == 2 and last['spec']['config']['tau'] == 0.
        for variant in by_name:
            metric = load_json(args.output/f'seed_{seed}/{variant}/test/metrics.json')
            assert metric['samples'] == 12
    # Completed runs are safe to re-open, with no additional training or test scoring.
    event_count = len(events)
    assert task.run_experiment(args, labels, rows, support, dataset, torch.device('cpu')) == complete
    assert len(events) == event_count


def test_tau_zero_resume_matches_uninterrupted(tmp_path, monkeypatch):
    torch.manual_seed(407)
    x = F.normalize(torch.randn(24, 4, 8), dim=-1)
    y = torch.arange(24) % 6
    head = CountryHead(8, 6, 'linear').eval().requires_grad_(False)
    base = head(x.mean(1))
    labels = [str(i) for i in range(6)]
    support = [dict(label=label, train='4', unique_images='30') for label in labels]
    args = (407, (x, y, base), (x[:12], y[:12], base[:12]), labels, support,
            torch.device('cpu'), {'global_kind': 'linear_ce'})
    config = dict(task.CE_CONFIG, epochs=3, batch_size=8)
    full = task.fit_reranker(tmp_path/'full', *args, config=config)
    import geofusion.streetclip_lora_rerank as training
    original = training.save_checkpoint

    def fail(path, state):
        original(path, state)
        if Path(path).name == 'last.pt' and state['epoch'] == 1:
            raise RuntimeError('interrupted CE training')

    monkeypatch.setattr(training, 'save_checkpoint', fail)
    with pytest.raises(RuntimeError, match='interrupted CE'):
        task.fit_reranker(tmp_path/'resumed', *args, config=config)
    monkeypatch.setattr(training, 'save_checkpoint', original)
    resumed = task.fit_reranker(tmp_path/'resumed', *args, config=config)
    assert (full['epoch'], full['weight']) == (resumed['epoch'], resumed['weight'])
    a = torch.load(tmp_path/'full/last.pt', weights_only=True)
    b = torch.load(tmp_path/'resumed/last.pt', weights_only=True)
    assert a['history'] == b['history']
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
