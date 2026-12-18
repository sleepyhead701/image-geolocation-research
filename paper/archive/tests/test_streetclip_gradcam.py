import numpy as np
from PIL import Image
import pytest
import torch

from geofusion.streetclip_gradcam import spatial_gradcam, content_bounds, project_cam, compute_gradcams
from geofusion.foundation_train import CountryHead


def test_cam_excludes_cls_and_keeps_rectangular_patch_order():
    a = torch.tensor([[[1000.], [1.], [2.], [3.], [4.], [5.], [6.]]])
    g = torch.ones_like(a); g[:, 0] = 1000
    cam, signed, diagnostics = spatial_gradcam(a, g, 2, 3)
    np.testing.assert_allclose(signed, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(cam, np.array([[1, 2, 3], [4, 5, 6]])/6)
    assert diagnostics['patch_gradient_l1'] == 6


def test_letterbox_removal_uses_the_exact_asymmetric_integer_padding():
    assert content_bounds((1536, 662), (504, 224)) == (0, 3, 504, 220)
    projected = project_cam(np.ones((16, 36), dtype=np.float32), (1536, 662), (504, 224))
    assert projected.shape == (662, 1536)
    np.testing.assert_allclose(projected, 1)


def test_real_tiny_clip_has_nonzero_patch_gradients_with_frozen_weights():
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
    torch.manual_seed(406)
    config = CLIPVisionConfig(hidden_size=32, intermediate_size=64, projection_dim=16,
                              num_hidden_layers=2, num_attention_heads=4,
                              image_size=28, patch_size=14)
    model = CLIPVisionModelWithProjection(config).eval().requires_grad_(False)
    head = CountryHead(16, 5).eval().requires_grad_(False)
    pixels = torch.randn(1, 3, 28, 56)
    result, maps = compute_gradcams(model, head, pixels)
    with torch.inference_mode():
        values = model(pixel_values=pixels, interpolate_pos_encoding=True).image_embeds
        expected = head(torch.nn.functional.normalize(values.float(), dim=1))[0]
    torch.testing.assert_close(result, expected)
    assert set(maps) == {'class_logit', 'contrastive_margin'}
    for m in maps.values():
        assert m['positive'].shape == (2, 4)
        assert m['diagnostic']['patch_gradient_l1'] > 0
    assert all(p.grad is None for p in model.parameters())
    with torch.inference_mode(), pytest.raises(RuntimeError, match='inference_mode'):
        compute_gradcams(model, head, pixels)
