import json
from pathlib import Path

import pytest
import torch

import geofusion.streetclip_linear_la_rerank as task
from geobaseline.io import save_csv
from geofusion.foundation_train import CountryHead, classifier_loss
from geofusion.residual_cache import atomic_json


torch.set_num_threads(1)


def validation_rows():
    return [dict(head=f'linear_{tau}', tau=tau, seed=seed, val_macro_f1=macro, val_top1=top)
            for tau, macro, top in [(.25, .7, .8), (.5, .71, .79), (.75, .65, .7)]
            for seed in (406, 407, 408)]


def test_tau_is_one_validation_choice_across_seeds_and_rejects_incomplete_grid():
    rows = validation_rows()
    selected, grid = task.select_tau(rows)
    assert selected['tau'] == .5 and len(grid) == 3
    # Passing test-looking fields cannot change this validation-only selector.
    for row in rows:
        row['test_macro_f1'] = .99 if row['tau'] == .75 else .01
    assert task.select_tau(rows)[0] == selected
    with pytest.raises(ValueError, match='exactly one'):
        task.select_tau(rows[:-1])
    with pytest.raises(ValueError, match='exactly one'):
        task.select_tau([*rows, rows[0]])
    with pytest.raises(ValueError, match='No validation'):
        task.select_tau([])


def test_tau_ties_use_top1_then_lower_tau():
    rows = validation_rows()
    for row in rows:
        row['val_macro_f1'] = .7
        row['val_top1'] = .8
    assert task.select_tau(rows)[0]['tau'] == .25
    for row in rows:
        if row['tau'] == .5:
            row['val_top1'] = .81
    assert task.select_tau(rows)[0]['tau'] == .5


def test_output_cannot_overlap_sources_in_either_direction(tmp_path):
    source = tmp_path/'old_run'
    for output in (source, source/'new', tmp_path):
        with pytest.raises(ValueError, match='separate'):
            task.separate_output(output, [source])
    task.separate_output(tmp_path/'new_run', [source])


def test_frozen_linear_logits_and_candidate_scores_keep_same_top5():
    torch.manual_seed(406)
    global_head = CountryHead(8, 6, 'linear').eval().requires_grad_(False)
    local_head = CountryHead(8, 6)
    x = torch.randn(12, 8)
    crops = torch.randn(12, 4, 8)
    y = torch.arange(12) % 6
    base = global_head(x)
    original = {k: v.clone() for k, v in global_head.state_dict().items()}
    local = task.local_scores(local_head, crops, 'classwise')
    loss = classifier_loss(base+.5*local, y, 'logit_adjusted', [10, 9, 8, 7, 6, 1], .25)
    loss.backward()
    assert global_head.linear.weight.grad is None
    assert local_head.linear.weight.grad.abs().sum() > 0
    for name, value in global_head.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    before, _ = task.rerank(base, None, 0.)
    after, _ = task.rerank(base, local.detach(), .75)
    assert torch.equal(before.sort(1).values, after.sort(1).values)
    assert torch.equal(before, task.rerank(base, local.detach(), 0.)[0])


def test_local_resume_with_linear_global_and_selected_tau(tmp_path, monkeypatch):
    torch.manual_seed(8)
    labels = [str(i) for i in range(6)]
    support = [dict(label=str(i), train='4', unique_images='30') for i in range(6)]
    x = torch.nn.functional.normalize(torch.randn(24, 4, 8), dim=-1)
    y = torch.arange(24) % 6
    base = CountryHead(8, 6, 'linear').eval().requires_grad_(False)(x.mean(1))
    args = (406, (x, y, base), (x[:12], y[:12], base[:12]), labels, support,
            torch.device('cpu'), {'global_kind': 'linear', 'tau': .25})
    config = dict(task.CONFIG, epochs=3, tau=.25, batch_size=8)
    full = task.fit_reranker(tmp_path/'full', *args, config=config)
    import geofusion.streetclip_lora_rerank as training
    original = training.save_checkpoint

    def fail(path, state):
        original(path, state)
        if Path(path).name == 'last.pt' and state['epoch'] == 1:
            raise RuntimeError('interrupted')

    monkeypatch.setattr(training, 'save_checkpoint', fail)
    with pytest.raises(RuntimeError, match='interrupted'):
        task.fit_reranker(tmp_path/'resumed', *args, config=config)
    monkeypatch.setattr(training, 'save_checkpoint', original)
    resumed = task.fit_reranker(tmp_path/'resumed', *args, config=config)
    assert (full['epoch'], full['weight'], full['val_macro_f1']) == (resumed['epoch'], resumed['weight'], resumed['val_macro_f1'])
    a = torch.load(tmp_path/'full/last.pt', weights_only=True)
    b = torch.load(tmp_path/'resumed/last.pt', weights_only=True)
    assert a['history'] == b['history']
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    with pytest.raises(ValueError, match='resume plan'):
        task.fit_reranker(tmp_path/'resumed', *args, config=dict(config, tau=.5))


def test_old_reference_is_reconstructed_and_rejects_changed_targets(tmp_path):
    labels = [str(i) for i in range(6)]
    records = [dict(relative_path=f'{i}.jpg', label_id=str(i)) for i in range(6)]
    support = [dict(label=str(i), train='4', unique_images='12' if i < 3 else '30') for i in range(6)]
    ids = torch.tensor([[(i+j) % 6 for j in range(5)] for i in range(6)])
    y = torch.arange(6)
    metric = task.rank_report(ids, y, labels, support)[0]
    atomic_json(tmp_path/'metrics.json', metric)
    rows = [dict(relative_path=r['relative_path'], true_label=labels[i], predicted_label=labels[i],
                 top5_labels=json.dumps([labels[k] for k in ids[i].tolist()]),
                 top5_scores=json.dumps([.4, .3, .15, .1, .05])) for i, r in enumerate(records)]
    save_csv(tmp_path/'predictions.csv', rows, list(rows[0]))
    actual, _ = task.saved_reference(tmp_path, records, labels, support, torch.device('cpu'))
    assert torch.equal(actual, ids)
    rows[0]['true_label'] = '1'
    save_csv(tmp_path/'predictions.csv', rows, list(rows[0]))
    with pytest.raises(ValueError, match='target labels'):
        task.saved_reference(tmp_path, records, labels, support, torch.device('cpu'))
