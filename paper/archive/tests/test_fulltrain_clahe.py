import json

import numpy as np
import pytest
import torch

from geofusion.fulltrain_clahe_study import fuse, read_scores, save_scores, score_spec, select_fusion
from geofusion.streetclip_rerank import rerank


def test_fusion_replays_each_existing_branch_and_never_expands_candidates():
    torch.manual_seed(406)
    base = torch.randn(30, 12)
    clahe = torch.randn_like(base)*100
    dense = torch.randn_like(base)*100
    for a, b, local in [(.75, 0., clahe), (0., 1., dense)]:
        ids, scores = fuse(base, clahe, dense, a, b)
        expected_ids, expected_scores = rerank(base, local, a+b)
        assert torch.equal(ids, expected_ids)
        torch.testing.assert_close(scores, expected_scores, rtol=0, atol=0)
    ids, _ = fuse(base, clahe, dense, 1.5, 1.5)
    assert torch.equal(ids.sort(1).values, base.topk(5, 1).indices.sort(1).values)
    ids, _ = fuse(base, clahe, dense, 0., 0.)
    assert torch.equal(ids, base.topk(5, 1).indices)


def test_validation_grid_includes_both_controls_and_prefers_baseline_ties():
    labels = [str(i) for i in range(6)]
    support = [{'label': str(i), 'train': 10, 'val': 1, 'test': 1, 'unique_images': 12} for i in range(6)]
    base = torch.tensor([[5., 4., 3., 2., 1., 0.]])
    zero = torch.zeros_like(base)
    chosen = select_fusion(base, zero, zero, torch.tensor([0]), labels, support)
    assert chosen['clahe_weight'] == chosen['uniform_weight'] == 0.
    assert chosen['test_used_for_selection'] is False
    # The CLAHE branch can correct a validation error without using any test inputs.
    clahe = torch.tensor([[0., 20., 0., 0., 0., 0.]])
    chosen = select_fusion(base, clahe, zero, torch.tensor([1]), labels, support)
    assert chosen['clahe_weight'] > 0 and chosen['uniform_weight'] == 0.


def test_score_transfer_pins_row_order_encoder_head_and_bytes(tmp_path):
    rows = [{'relative_path': f'{i}.jpg'} for i in range(3)]
    spec = score_spec(rows, 406, 'val', 'base-sha', 'head-sha')
    expected = torch.randn(3, 124)
    save_scores(tmp_path/'nested/val', expected, spec)
    directory = tmp_path/'nested/val'
    torch.testing.assert_close(read_scores(directory, spec, 'cpu'), expected, rtol=0, atol=0)
    for bad in [score_spec(list(reversed(rows)), 406, 'val', 'base-sha', 'head-sha'),
                score_spec(rows, 406, 'test', 'base-sha', 'head-sha'),
                score_spec(rows, 406, 'val', 'other-base', 'head-sha'),
                score_spec(rows, 406, 'val', 'base-sha', 'other-head')]:
        with pytest.raises(ValueError, match='provenance'):
            read_scores(directory, bad, 'cpu')
    a = np.load(directory/'scores.npy', mmap_mode='r+'); a[0, 0] += 1; a.flush(); del a
    with pytest.raises(ValueError, match='bytes'):
        read_scores(directory, spec, 'cpu')


def test_clahe_failed_scientific_stage_never_releases_second(tmp_path, monkeypatch):
    import geofusion.fulltrain_clahe_schedule as task
    (tmp_path/'clahe').mkdir()
    (tmp_path/'clahe/complete.json').write_text(json.dumps({'mode': 'clahe', 'all_three_seeds_complete': False}))
    monkeypatch.setattr(task, 'check_current', lambda *a: None)
    monkeypatch.setattr(task, 'run', lambda *a: pytest.fail('Must not change Slurm after failure'))
    with pytest.raises(ValueError, match='did not complete'):
        task.release_second({'output_root': str(tmp_path)})


def test_clahe_pair_delays_existing_second_job_and_never_submits_more(tmp_path, monkeypatch):
    import geofusion.fulltrain_clahe_schedule as task
    source = str(tmp_path/'source')
    pair = {'source': source, 'output_root': str(tmp_path), 'minimum_break_seconds': 14400,
            'jobs': {m: {'job_id': j, 'batch': source+'/'+m+'.sbatch', 'comment': 'pair_'+m}
                     for m, j in [('clahe', '101'), ('uniform_clahe', '102')]}}
    (tmp_path/'clahe').mkdir()
    (tmp_path/'clahe/complete.json').write_text(json.dumps({'mode': 'clahe', 'all_three_seeds_complete': True, 'old_inputs_unchanged': True}))
    monkeypatch.setattr(task, 'check_current', lambda *a: None)
    changed = None; released = False; commands = []
    def fake(command):
        nonlocal changed, released
        commands.append(command)
        if command[:2] == ['scontrol', 'update']:
            changed = command[-1].split('=', 1)[1]; return ''
        if command[:2] == ['scontrol', 'release']:
            assert changed is not None; released = True; return ''
        j = pair['jobs']['uniform_clahe']
        return ' '.join(f'{k}={v}' for k, v in dict(JobId='102', Command=j['batch'], WorkDir=source,
            Comment=j['comment'], JobState='PENDING', Reason='Dependency' if released else 'JobHeldUser',
            Dependency='afterok:101(unfulfilled)', EligibleTime=changed or 'Unknown').items())
    monkeypatch.setattr(task, 'run', fake)
    task.release_second(pair)
    assert released and not any(c[0] == 'sbatch' for c in commands)
    assert all('102' in ' '.join(c) for c in commands)


def test_four_hour_guard_exits_without_waiting_on_gpu(monkeypatch):
    import geofusion.fulltrain_clahe_schedule as task
    from datetime import datetime
    ended = datetime.now().replace(microsecond=0).isoformat()
    monkeypatch.setattr(task, 'run', lambda *a: f'101|COMPLETED|{ended}|')
    with pytest.raises(ValueError, match='without GPU sleep'):
        task.check_previous('101', 14400)


def test_two_stage_cpu_flow_seals_every_seed_before_test_and_reuses_heads(tmp_path, monkeypatch):
    """Real head optimization/export/replay, with small synthetic cached features."""
    import geofusion.fulltrain_clahe_study as task
    from geobaseline.io import file_sha256
    from geofusion.foundation_train import CountryHead
    from geofusion.streetclip_lora_rerank import CONFIG, fit_reranker
    from geofusion.streetclip_rerank import evaluate, local_scores
    from geofusion.streetclip_xai_rerank import lock_candidates
    torch.set_num_threads(1); torch.manual_seed(406)
    labels = [str(i) for i in range(124)]
    support = [{'label': str(i), 'train': 1, 'val': 1, 'test': 1,
                'unique_images': [12,50,250,600][i%4]} for i in range(124)]
    rows = [{'relative_path': f'{split}/{i}.png', 'split': split, 'label': str(i), 'label_id': i}
            for split in ['train','val','test'] for i in range(4)]
    features = {s: torch.nn.functional.normalize(torch.randn(4,4,768), dim=-1) for s in ['train','val','test']}
    dense = {s: torch.nn.functional.normalize(torch.randn(4,1,768), dim=-1) for s in ['val','test']}
    logits = torch.randn(4,124); logits[range(4),range(4)] += 5
    locked = lock_candidates(logits, logits); y = torch.arange(4)
    frozen = CountryHead(768,124).eval().requires_grad_(False)
    uniform = CountryHead(768,124).eval().requires_grad_(False)
    base = tmp_path/'base'; uniform_run = tmp_path/'uniform'; output = tmp_path/'output'
    proof = {str(s): {'inference.pt': 'base-sha'} for s in task.SEEDS}
    config = {'base_run': str(base), 'uniform_run': str(uniform_run), 'output_root': str(output),
              'expected_uniform': {str(s): {'inference.pt': {'sha256': 'uniform-sha'}} for s in task.SEEDS}}
    records = [r for r in rows if r['split'] == 'test']
    for seed in task.SEEDS:
        scores, ids = locked.topk(5,1)
        evaluate(base/f'seed_{seed}/ltsoups_rerank/test', ids, scores, y, records, labels, support, task.MANIFEST, seed)
        ids, scores = rerank(locked, local_scores(uniform,dense['test'],'classwise'), .25)
        evaluate(uniform_run/f'seed_{seed}/uniform_dense/test', ids, scores, y, records, labels, support, task.MANIFEST, seed)
    before = {str(p): file_sha256(p) for root in [base, uniform_run] for p in root.rglob('*') if p.is_file()}
    monkeypatch.setattr(task, 'load_heads', lambda *a: (frozen,frozen,{}))
    monkeypatch.setattr(task, 'make_encoder', lambda *a: (None,None))
    monkeypatch.setattr(task, 'forward_check', lambda *a: {'matches_base': True})
    def base_scores(*args):
        split = args[2]; rec = [r for r in rows if r['split'] == split]
        return logits,locked,logits,y,rec
    monkeypatch.setattr(task, 'base_scores', base_scores)
    def clahe_features(config, out, scratch, seed, split, *args):
        if split == 'test':
            assert (out/'all_seeds_sealed_before_test.json').is_file()
            assert all((out/f'seed_{s}/selection_sealed_before_test.json').is_file() for s in task.SEEDS)
        return features[split]
    monkeypatch.setattr(task, 'clahe_features', clahe_features)
    monkeypatch.setattr(task, 'fit_reranker', lambda *a: fit_reranker(*a, config=dict(CONFIG, epochs=1)))
    out = output/'clahe'
    results = task.clahe_run(config,out,tmp_path/'scratch',labels,rows,support,proof,torch.device('cpu'),None)
    assert len(results['fulltrain_clahe']) == 3
    task.atomic_json(out/'complete.json', {'all_three_seeds_complete':True,'old_inputs_unchanged':True})
    # The second stage must perform no training and must leave all prior output bytes intact.
    protected = {str(p): file_sha256(p) for p in out.rglob('*') if p.is_file()}
    monkeypatch.setattr(task, 'fit_reranker', lambda *a: pytest.fail('Stage 2 must reuse both heads'))
    monkeypatch.setattr(task, 'load_uniform', lambda *a: (uniform, {'weight':.25,'auxiliary_head':uniform.state_dict()}))
    def split_features(config, out, scratch, seed, split, *args):
        if split == 'test': assert (out/'all_seeds_sealed_before_test.json').is_file()
    monkeypatch.setattr(task, 'split_features', split_features)
    monkeypatch.setattr(task, 'dense_tensor', lambda scratch,seed,split,device: dense[split])
    result = task.uniform_clahe_run(config,output/'uniform_clahe',tmp_path/'scratch2',labels,rows,support,proof,torch.device('cpu'),None)
    assert len(result['fulltrain_uniform_clahe']) == 3
    assert protected == {str(p): file_sha256(p) for p in out.rglob('*') if p.is_file()}
    assert before == {str(p): file_sha256(p) for root in [base,uniform_run] for p in root.rglob('*') if p.is_file()}
