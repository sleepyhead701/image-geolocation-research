import json
import pytest
import torch

def test_v2_two_stage_flow_reuses_only_trained_components(tmp_path, monkeypatch):
    """Real head optimization/export/replay, with small synthetic cached features."""
    import geofusion.fulltrain_clahe_v2 as task
    from geobaseline.io import file_sha256
    from geofusion.foundation_train import CountryHead
    from geofusion.streetclip_lora_rerank import CONFIG
    from geofusion.trained_clahe_head import fit_reranker, verify_trained_checkpoint
    from geofusion.streetclip_rerank import evaluate, local_scores, rerank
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
    assert len(results['trained_clahe_nonzero_validation']) == 3
    for seed in task.SEEDS:
        info=verify_trained_checkpoint(out/f'seed_{seed}/auxiliary')
        assert info['head_epoch'] >= 1 and info['training_steps'] >= 1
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
    for seed in task.SEEDS:
        selected=json.loads((output/f'uniform_clahe/seed_{seed}/selection_sealed_before_test.json').read_text())
        assert selected['clahe_head_epoch'] >= 1 and selected['clahe_training_steps'] >= 1
    assert protected == {str(p): file_sha256(p) for p in out.rglob('*') if p.is_file()}
    assert before == {str(p): file_sha256(p) for root in [base,uniform_run] for p in root.rglob('*') if p.is_file()}
