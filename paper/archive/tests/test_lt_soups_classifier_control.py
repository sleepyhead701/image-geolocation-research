import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from geobaseline.io import file_sha256, load_json
from geofusion import lt_soups_classifier_control as control
from geofusion.foundation_train import CountryHead
from geofusion.residual_cache import atomic_json


def test_only_final_classifier_tau_can_change():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    old = load_json(root/'configs/lt_soups_geolocation.json')
    new = load_json(root/'configs/lt_soups_classifier_tau05.json')
    control.validate_control_config(old, new)
    assert control.changed_fields(old, new) == ['classifier.tau']
    for key in ('lr', 'epochs', 'ema_decay'):
        bad = copy.deepcopy(new)
        bad['classifier'][key] += 1
        with pytest.raises(ValueError):
            control.validate_control_config(old, bad)
    bad = copy.deepcopy(new); bad['finetune']['tau'] = .5
    with pytest.raises(ValueError):
        control.validate_control_config(old, bad)


def test_control_reuses_merged_init_and_fixed_local_seals_all_and_preserves_old(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    labels = list('abcdef')
    support = [{'label': label, 'train': '4', 'unique_images': '10' if i < 3 else '30'}
               for i, label in enumerate(labels)]
    rows = [{'relative_path': f'{split}_{i}.jpg', 'split': split, 'label_id': str(i % 6),
             'label': labels[i % 6]} for split, n in [('train', 24), ('val', 12), ('test', 12)]
            for i in range(n)]
    rng = np.random.default_rng(42)
    x = rng.normal(size=(48, 8)).astype('float32')
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    args = SimpleNamespace(source_run=tmp_path/'old', output=tmp_path/'new', baseline=tmp_path/'baseline')
    config = {'classifier': {'epochs': 2, 'batch_size': 8, 'lr': .001, 'weight_decay': .0001,
                             'tau': .5, 'ema_decay': .99}}
    plan = {'config': config, 'source_inputs': {}, 'baseline_inputs': {'reference': 'fixed'}}
    for seed in control.SEEDS:
        old = args.source_run/f'seed_{seed}'
        (old/'features').mkdir(parents=True)
        np.save(old/'features/global.npy', x)
        np.save(old/'features/crops.npy', np.repeat(x[:, None, :], 4, axis=1))
        torch.manual_seed(seed)
        merged = CountryHead(8, 6).state_dict()
        torch.save({'head': merged}, old/'merged.pt')
        # A different old final head ensures the control cannot warm-start from it.
        old_head = CountryHead(8, 6)
        bundle = {'head': old_head.state_dict(), 'local_head': CountryHead(8, 6).state_dict(),
                  'deltas': {'fixed': torch.ones(2, 2)}, 'lambda': .75, 'scale': 25., 'seed': seed}
        torch.save(bundle, old/'inference.pt')
        plan['source_inputs'][str(seed)] = {'bundle_sha256': file_sha256(old/'inference.pt')}
        tx = torch.from_numpy(x[36:]); targets = torch.arange(12) % 6
        with torch.no_grad():
            logits = old_head(tx); ids = logits.topk(5, dim=1).indices
        for directory in (old/'ltsoups_global/test', old/'ltsoups_rerank/test',
                          old/'baseline_release_global/test', args.baseline/f'seed_{seed}/test'):
            control.evaluate(directory, ids, logits.gather(1, ids), targets,
                             rows[36:], labels, support, 'toy', seed)
    args.output.mkdir()
    before = control.inventory(args.source_run)
    baseline_before = control.inventory(args.baseline)
    atomic_json(args.output/'protected_source_inventory.json', before)
    actual_fit = control.fit_classifier
    calls = []

    def checked_fit(directory, seed, train, validation, labels, support, config, provenance, initial):
        expected = control.load_weights(args.source_run/f'seed_{seed}/merged.pt')['head']
        assert control.tensors_equal(initial, expected)
        assert config['tau'] == .5 and config['ema_decay'] == .99
        calls.append(seed)
        return actual_fit(directory, seed, train, validation, labels, support, config, provenance, initial)

    monkeypatch.setattr(control, 'fit_classifier', checked_fit)
    monkeypatch.setattr(control, 'MANIFEST', 'toy')
    monkeypatch.setattr(control, 'COUNTS', {'train': 24, 'val': 12, 'test': 12})
    monkeypatch.setattr(control, 'verify_sources', lambda *args: plan['baseline_inputs'])
    prepared = labels, rows, support, {}
    for seed in control.SEEDS:
        control.train_seed(args, seed, prepared, config, plan, torch.device('cpu'))
        assert not (args.output/f'seed_{seed}/classifier_tau05_global/test').exists()
        original = control.load_weights(args.source_run/f'seed_{seed}/inference.pt')
        new = control.load_weights(args.output/f'seed_{seed}/inference.pt')
        assert new['lambda'] == original['lambda']
        assert control.tensors_equal(new['local_head'], original['local_head'])
        assert control.tensors_equal(new['deltas'], original['deltas'])
    original_split = control.global_split

    def guarded(cache, rows, split, device):
        if split == 'test':
            seals = load_json(args.output/'all_seeds_sealed_before_test.json')
            assert {s['seed'] for s in seals['seeds']} == set(control.SEEDS)
        return original_split(cache, rows, split, device)

    monkeypatch.setattr(control, 'global_split', guarded)
    result = control.evaluate_all(args, prepared, config, plan, torch.device('cpu'))
    assert calls == [406, 407, 408]
    assert result['all_three_seeds_complete'] and result['original_inputs_unchanged']
    assert result['reranker_retrained'] is False and result['training_runs'] == 3
    assert len(result['results']) == 6
    assert before == control.inventory(args.source_run)
    assert baseline_before == control.inventory(args.baseline)
