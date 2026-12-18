import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

import geofusion.streetclip_xai_regions as task
from geofusion.foundation_train import CountryHead
from geofusion.streetclip_xai_rerank import lock_candidates, select_branch, BRANCHES
from geobaseline.io import file_sha256


torch.set_num_threads(1)


def test_finer_cam_subtracts_signed_activation_before_relu():
    signed = torch.tensor([[[[-2., 3.]], [[-4., 1.]]]])
    difference = task.contrastive_maps(signed)
    torch.testing.assert_close(difference[:, 0], torch.tensor([[[2., 2.]]]))
    assert difference.clamp_min(0)[0, 0, 0, 0] == 2
    # ReLU-first map subtraction would discard this discriminative signal.
    assert (signed.clamp_min(0)[:, 0]-signed.clamp_min(0)[:, 1])[0, 0, 0] == 0


def test_prediction_conditioned_maps_on_real_tiny_clip_preserve_forward_and_weights():
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
    from geofusion.streetclip_adapt import attach_lora
    torch.manual_seed(406)
    model = CLIPVisionModelWithProjection(CLIPVisionConfig(hidden_size=32, intermediate_size=64,
        projection_dim=16, num_hidden_layers=2, num_attention_heads=4, image_size=28, patch_size=14))
    attach_lora(model, {'last_blocks': 1, 'rank': 2, 'alpha': 4})
    model.eval().requires_grad_(False)
    head = CountryHead(16, 6).eval().requires_grad_(False)
    pixels = torch.randn(2, 3, 28, 56)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.inference_mode():
        expected = model(pixel_values=pixels, interpolate_pos_encoding=True).image_embeds
        feature = torch.nn.functional.normalize(expected.float(), dim=1)
        logits = head(feature)
    candidates = logits.topk(5, dim=1).indices
    # No input/target labels are accepted by this attribution API.
    actual = task.candidate_maps(model, head, pixels, candidates, [(140, 70), (160, 60)])
    torch.testing.assert_close(actual['global'], feature)
    torch.testing.assert_close(actual['logits'], logits)
    assert actual['gradcam_map'].shape == (2, 2, 4)
    assert actual['finer_map'].shape == (2, 2, 4)
    for key in ('uniform_dense', 'xai_dense'):
        assert actual[key].shape == (2, 1, 16)
        np.testing.assert_allclose(np.linalg.norm(actual[key], axis=-1), 1, atol=1e-6)
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())
    with torch.inference_mode(), pytest.raises(RuntimeError, match='inference_mode'):
        task.candidate_maps(model, head, pixels, candidates, [(140, 70), (160, 60)])


def test_regions_have_matched_size_budget_are_deterministic_and_ignore_ui():
    size = (1600, 700)
    random = task.random_boxes(size, 'query.jpg', 406)
    assert random == task.random_boxes(size, 'query.jpg', 406)
    assert random != task.random_boxes(size, 'other.jpg', 406)
    cam = np.zeros((21, 48), dtype=np.float32)
    cam[4:10, 8:16] = 1
    boxes = task.select_boxes(cam, size, random)
    for i, (r, x) in enumerate(zip(random, boxes)):
        fraction = .45 if i < 2 else .65
        assert r[2]-r[0] == x[2]-x[0] == round(1600*fraction)
        assert r[3]-r[1] == x[3]-x[1] == round(700*fraction)
        assert 0 <= x[0] < x[2] <= 1600 and 0 <= x[1] < x[3] <= 700
    assert boxes == task.select_boxes(cam, size, random)
    assert task.select_boxes(np.zeros_like(cam), size, random) == random
    valid = task.valid_patch_mask(size, (21, 48))
    assert not task.valid_patch_mask((1600, 400), (21, 48))[-1].any()  # letterbox padding
    assert not valid[1:2, 44:47].any()  # score overlay


def test_new_branch_cannot_expand_original_global_top5():
    global_logits = torch.tensor([[6., 5., 4., 3., 2., 1.]])
    old_full = global_logits+torch.tensor([[0., 0., 0., 0., 0., 999.]])
    locked = lock_candidates(old_full, global_logits)
    assert 5 not in locked.topk(5, dim=1).indices.tolist()[0]
    from geofusion.streetclip_rerank import rerank
    local = torch.tensor([[0., 0., 0., 0., 50., 99999.]])
    ids, _ = rerank(locked, local, 1.)
    assert ids[0, 0] == 4 and 5 not in ids.tolist()[0]


def test_validation_branch_selection_includes_no_change_control_and_all_seeds():
    rows = [dict(variant=name, seed=seed, val_macro_f1=.6 if name == 'reference_6432' else .59,
                 val_top1=.8) for name in ('reference_6432', *BRANCHES) for seed in (406, 407, 408)]
    assert select_branch(rows)[0]['variant'] == 'reference_6432'
    for row in rows:
        row['test_macro_f1'] = 1.0
        if row['variant'] == 'finer4':
            row['val_macro_f1'] = .7
    assert select_branch(rows)[0]['variant'] == 'finer4'
    with pytest.raises(ValueError, match='all three'):
        select_branch(rows[:-1])


def test_xai_multi_array_cache_resumes_exactly_and_rejects_other_seed(tmp_path, monkeypatch):
    data = tmp_path/'images'
    data.mkdir()
    rows = []
    for i in range(5):
        path = data/f'{i}.png'
        Image.new('RGB', (50, 30), (i+1, 10, 30)).save(path)
        rows.append(dict(relative_path=path.name, sha256=file_sha256(path)))
    head = CountryHead(3, 6).eval().requires_grad_(False)
    original = np.array([[1., 0., 0.]]*5, dtype='float32')

    def fake(images, paths, candidates, model, processor, head, device, seed):
        n = len(images)
        result = {key: np.tile(np.array([1., 0., 0.], dtype='float32'), (n, 4 if key in task.REGION_KEYS else 1, 1))
                  for key in task.FEATURE_KEYS}
        result.update(boxes=np.zeros((n, 3, 4, 4), dtype='int32'), maps=np.ones((n, 2, 21, 48), dtype='float16'),
                      global_=np.tile(np.array([1., 0., 0.], dtype='float32'), (n, 1)))
        result['global'] = result.pop('global_')
        return result

    monkeypatch.setattr(task, 'encode_region_batch', fake)
    args = (rows, data, None, None, head, torch.device('cpu'), {'seed': 406}, original)
    task.build_cache(tmp_path/'full', *args, workers=0, batch_size=2)
    calls = 0

    def fail(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('interrupted')
        return fake(*args)

    monkeypatch.setattr(task, 'encode_region_batch', fail)
    with pytest.raises(RuntimeError, match='interrupted'):
        task.build_cache(tmp_path/'resumed', *args, workers=0, batch_size=2)
    assert json.loads((tmp_path/'resumed/progress.json').read_text())['completed'] == 2
    monkeypatch.setattr(task, 'encode_region_batch', fake)
    task.build_cache(tmp_path/'resumed', *args, workers=0, batch_size=2)
    for key in (*task.FEATURE_KEYS, 'maps', 'boxes'):
        np.testing.assert_array_equal(np.load(tmp_path/'full'/(key+'.npy')), np.load(tmp_path/'resumed'/(key+'.npy')))
    with pytest.raises(ValueError, match='specification changed'):
        task.build_cache(tmp_path/'resumed', rows, data, None, None, head, torch.device('cpu'), {'seed': 407},
                         original, workers=0, batch_size=2)
