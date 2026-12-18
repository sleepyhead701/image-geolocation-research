import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from geofusion.image_consistency import DEFAULT, perturb, symmetric_kl, ramp_weight
from geofusion.consistency_pipeline import forecast_seconds


def test_runtime_forecast_uses_measured_floor_and_rejects_slow_job():
    assert forecast_seconds([2., 4.], 64, 7500) == 1.5 * 22500 + 3 * 3600
    assert forecast_seconds([10., 20.], 64, 7500) > 18 * 3600


def test_loss_is_symmetric_zero_when_equal_and_differentiates_both_views():
    a = torch.tensor([[2., -.5, 1.], [-1., 3., 0.]], requires_grad=True)
    b = torch.tensor([[0., 1., 2.], [2., -1., 0.]], requires_grad=True)
    assert symmetric_kl(a, a).item() == 0
    torch.testing.assert_close(symmetric_kl(a, b), symmetric_kl(b, a))
    loss = symmetric_kl(a, b)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0


def test_photometric_view_is_reproducible_preserves_size_and_global_rng():
    import random
    image = Image.fromarray(np.arange(80 * 40 * 3, dtype=np.uint8).reshape(40, 80, 3))
    state = random.getstate()
    one = perturb(image, 'country/image.jpg', 406, 1, DEFAULT)
    two = perturb(image, 'country/image.jpg', 406, 1, DEFAULT)
    assert random.getstate() == state and one.size == image.size
    np.testing.assert_array_equal(np.asarray(one), np.asarray(two))
    assert not np.array_equal(np.asarray(one), np.asarray(image))
    assert DEFAULT['geometric_transform'] == 'none'


def test_weight_ramps_only_from_train_progress():
    assert ramp_weight(DEFAULT, 1, 0, 100) == 0
    assert ramp_weight(DEFAULT, 1, 50, 100) == .05
    assert ramp_weight(DEFAULT, 2, 0, 100) == .1


def tiny_case(tmp_path):
    from geobaseline.io import file_sha256
    from geofusion.foundation_train import CountryHead
    from geofusion.streetclip_adapt import LoRALinear
    from geofusion.osv_adapt import GLOBAL
    root = tmp_path / 'images'
    root.mkdir()
    rows = []
    for i in range(18):
        p = root / f'{i}.png'
        Image.new('RGB', (40, 20), (i * 9 + 1, 90, 40)).save(p)
        rows.append({'relative_path': p.name, 'sha256': file_sha256(p), 'label_id': str(i % 3),
                     'split': 'train' if i < 12 else 'val'})
    def encode(images, model, *args):
        x = torch.tensor([[im.getpixel((0, 0))[0] / 255, im.getpixel((0, 0))[1] / 255, .5, 1.] for im in images])
        return torch.nn.functional.normalize(model(x), dim=1)
    torch.manual_seed(406)
    model = LoRALinear(torch.nn.Linear(4, 4), rank=2, alpha=4)
    head = CountryHead(4, 3, scale=2.)
    cfg = dict(GLOBAL, epochs=2, patience=9, micro_batch=2, effective_batch=4, workers=0, checkpoint_steps=1,
               lr_head=.01, lr_lora=.01)
    common = (None, root, rows, ['0', '1', '2'], [{'label': str(i), 'train': '4', 'unique_images': '20'} for i in range(3)], torch.device('cpu'), {'test': 'consistency'})
    return model, head, cfg, common, encode


def test_zero_weight_is_identical_to_original_baseline_and_enabled_loss_changes_training(tmp_path):
    from geofusion.osv_adapt import train_global
    model, head, cfg, args, encode = tiny_case(tmp_path)
    models = [copy.deepcopy(model) for _ in range(3)]
    heads = [copy.deepcopy(head) for _ in range(3)]
    for label, m, h, consistency in zip(('baseline', 'zero', 'enabled'), models, heads,
                                      (None, dict(DEFAULT, weight=0.), DEFAULT)):
        train_global(tmp_path / label, 406, m, h, *args, config=cfg, encode_fn=encode, consistency=consistency)
    for k, v in models[0].state_dict().items():
        torch.testing.assert_close(v, models[1].state_dict()[k], rtol=0, atol=0)
    assert any(not torch.equal(v, models[2].state_dict()[k]) for k, v in models[0].state_dict().items())


def test_mid_epoch_resume_with_consistency_matches_uninterrupted(tmp_path, monkeypatch):
    import geofusion.osv_adapt as task
    model, head, cfg, args, encode = tiny_case(tmp_path)
    second, second_head = copy.deepcopy(model), copy.deepcopy(head)
    task.train_global(tmp_path / 'full', 406, model, head, *args, config=cfg, encode_fn=encode, consistency=DEFAULT)
    save = task.save_checkpoint
    def interrupt(path, state):
        save(path, state)
        if Path(path).name == 'last.pt' and state.get('offset', 0) > 0:
            raise RuntimeError('interrupted')
    monkeypatch.setattr(task, 'save_checkpoint', interrupt)
    with pytest.raises(RuntimeError, match='interrupted'):
        task.train_global(tmp_path / 'resume', 406, second, second_head, *args, config=cfg, encode_fn=encode, consistency=DEFAULT)
    monkeypatch.setattr(task, 'save_checkpoint', save)
    task.train_global(tmp_path / 'resume', 406, second, second_head, *args, config=cfg, encode_fn=encode, consistency=DEFAULT)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, second.state_dict()[k], rtol=0, atol=0)
