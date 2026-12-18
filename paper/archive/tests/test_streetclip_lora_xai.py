import numpy as np
import torch

from geofusion.streetclip_lora_xai import fixed_margin_drops, stratified_cases


def test_occlusion_keeps_original_target_when_prediction_flips():
    # A dynamic top-k would incorrectly hide the effect when masking flips A to B.
    original = torch.tensor([5., 3., 0.])
    occluded = torch.tensor([[1., 4., 0.], [6., 2., 0.]])
    target, runner, margin, drops = fixed_margin_drops(original, occluded)
    assert (target, runner, margin) == (0, 1, 2.)
    np.testing.assert_allclose(drops, [5., -2.])


def test_stratification_covers_rare_classes_without_predictions():
    support, records = [], []
    for group, size in enumerate([10, 50, 200, 800]):
        for j in range(4):
            label = f'{group}_{j}'
            support.append({'label': label, 'unique_images': size})
            records.extend({'label': label, 'relative_path': f'{label}/{i}.jpg'} for i in range(2))
    chosen = stratified_cases(records, support)
    assert len(chosen) == 12
    assert len({c['row']['label'] for c in chosen}) == 12
    assert {c['group'] for c in chosen} == {'1-19', '20-99', '100-499', '500+'}
    assert chosen == stratified_cases(records, support)
