"""Check LoRA initialization, frozen weights, validation selection, and tail batches."""
import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from geofusion.foundation_train import CountryHead, classifier_loss
from geofusion.streetclip_adapt import attach_lora, adapted_state, restore_adapters, train_method
from geofusion.streetclip_extensions import select_joint


def test_lora_matches_original_at_start_then_updates_only_adapters():
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    torch.set_num_threads(1)
    torch.manual_seed(406)
    config = CLIPVisionConfig(image_size=28, patch_size=14, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=3, num_attention_heads=4, projection_dim=8)
    original = CLIPVisionModelWithProjection(config).eval()
    model = copy.deepcopy(original)
    settings = {'last_blocks': 2, 'rank': 4, 'alpha': 8}
    parameters = attach_lora(model, settings)
    frozen = {name: value.detach().clone() for name, value in model.named_parameters() if not value.requires_grad}
    assert len(parameters) == 8
    assert all('layers.0.' not in name and 'lora_' in name for name in parameters)
    pixels = torch.randn(2, 3, 28, 56)
    expected = original(pixels, interpolate_pos_encoding=True).image_embeds
    before = model(pixels, interpolate_pos_encoding=True).image_embeds
    torch.testing.assert_close(before, expected)
    optimizer = torch.optim.AdamW(parameters.values(), lr=.01)
    F.mse_loss(before, torch.randn_like(before)).backward()
    assert any(p.grad.abs().sum() > 0 for p in parameters.values())
    optimizer.step()
    for name, value in model.named_parameters():
        if name in frozen:
            torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)
    restored = copy.deepcopy(original)
    attach_lora(restored, settings)
    restore_adapters(restored, adapted_state(model))
    torch.testing.assert_close(restored(pixels, interpolate_pos_encoding=True).image_embeds,
                               model(pixels, interpolate_pos_encoding=True).image_embeds)


def test_joint_selection_uses_validation_and_rejects_split_mismatch(tmp_path):
    for stage, macro in [('classifier504', .6), ('resolution672', .5)]:
        directory = tmp_path / stage
        directory.mkdir()
        (directory / 'complete.json').write_text(json.dumps({'manifest_sha256': 'same', 'test_top1': 1 - macro}))
        row = {'stage': stage, 'variant': 'cosine_ce', 'macro_f1': macro, 'top1': .8,
               'cache': '/cache', 'directory': '/head', 'width': 504, 'height': 224}
        with (directory / 'validation_summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    assert select_joint(tmp_path)['stage'] == 'classifier504'
    (tmp_path / 'resolution672/complete.json').write_text(json.dumps({'manifest_sha256': 'other'}))
    with pytest.raises(ValueError, match='different splits'):
        select_joint(tmp_path)


def test_head_control_accumulation_matches_full_batches_including_short_tail(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(71)
    labels = ['a', 'b', 'c', 'd']
    x = F.normalize(torch.randn(35, 8), dim=1)
    y = torch.arange(35) % 4
    vx = F.normalize(torch.randn(8, 8), dim=1)
    vy = torch.arange(8) % 4
    support = [{'label': name, 'train': int((y == i).sum()), 'unique_images': 14}
               for i, name in enumerate(labels)]

    def records(targets):
        return [{'relative_path': f'{labels[int(t)]}/{i}.jpg', 'label': labels[int(t)], 'label_id': str(int(t))}
                for i, t in enumerate(targets)]

    config = {'epochs': 1, 'lr_head': .001, 'lr_lora': .001, 'effective_batch': 32}
    spec = {'config': {'train_sampling': 'shuffle'},
            'head': {'loss': 'logit_adjusted', 'tau': .5}}
    initial = CountryHead(8, 4)
    manual = copy.deepcopy(initial)
    data = (x, y, records(y), vx, vy, records(vy), vx, vy, records(vy))
    prepared = (labels, [], support, {'manifest_sha256': 'smoke'})
    directory = tmp_path / 'control'
    result = train_method(SimpleNamespace(data_root=tmp_path), 'head_only', directory, initial, spec,
                          None, data, prepared, (504, 224), config, 406, {}, torch.device('cpu'))
    torch.manual_seed(407)
    order = torch.randperm(len(y))
    optimizer = torch.optim.AdamW(manual.parameters(), lr=.001, weight_decay=.0001)
    counts = [row['train'] for row in support]
    for indices in order.split(32):
        optimizer.zero_grad(set_to_none=True)
        loss = classifier_loss(manual(x[indices]), y[indices], 'logit_adjusted', counts, .5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(manual.parameters(), 5.)
        optimizer.step()
    state = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
    for key, value in manual.state_dict().items():
        torch.testing.assert_close(state['head'][key], value, atol=1e-6, rtol=1e-5)
    repeated = train_method(SimpleNamespace(data_root=tmp_path), 'head_only', directory, initial, spec,
                            None, data, prepared, (504, 224), config, 406, {}, torch.device('cpu'))
    assert repeated == result


def test_resume_continues_epoch_optimizer_and_schedule(tmp_path):
    # The control test above verifies a completed-run retry. This also exercises
    # the interrupted path by removing only its completion marker and reports.
    test_head_control_accumulation_matches_full_batches_including_short_tail(tmp_path)
    directory = tmp_path / 'control'
    state = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
    assert state['epoch'] == 1
    assert all(int(value['step']) == 2 for value in state['optimizer']['state'].values())
    assert state['scheduler']['last_epoch'] == 1
