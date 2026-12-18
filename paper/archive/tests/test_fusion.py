import numpy as np
from PIL import Image, ImageDraw
import torch

from geofusion.road import extract_road, ROAD_DIM, valid_scene_mask
from geofusion.model import GeoFusion
from geofusion.cache import select_boxes


def test_road_missing_and_marked():
    blank = Image.new("RGB", (640, 320), (30, 30, 30))
    values = extract_road(blank)
    assert values.shape == (ROAD_DIM,) and np.isfinite(values).all()
    assert values[-2] == 0
    marked = blank.copy()
    draw = ImageDraw.Draw(marked)
    # The right-hand paint remains outside navigation-arrow and minimap masks.
    draw.line([(400, 310), (360, 170)], fill=(240, 240, 240), width=6)
    result = extract_road(marked)
    assert result[0] > values[0]
    assert result[-2] == 1


def test_ui_is_excluded():
    mask = valid_scene_mask((1000, 500))
    assert mask[20, 950] == 0
    assert mask[200, 500] == 255
    assert mask[490, 950] == 0


def test_detector_filters_ui_and_small_boxes():
    class Boxes:
        xyxy = torch.tensor([[850., 0., 990., 60.], [100., 100., 103., 103.], [100., 150., 150., 210.]])
        conf = torch.tensor([.9, .8, .7])
    class Result:
        boxes = Boxes()
    boxes, scores = select_boxes(Result(), Image.new("RGB", (1000, 500)), 4)
    assert len(boxes) == len(scores) == 1
    np.testing.assert_allclose(boxes[0], [.1, .3, .15, .42])


def test_fusion_missing_crops_and_each_branch_gradients():
    torch.set_num_threads(2)
    model = GeoFusion(7, pretrained=False)
    model.set_phase(False)
    model.train()
    scene = torch.rand(2, 3, 64, 128)
    crops = torch.rand(2, 2, 3, 64, 64)
    mask = torch.tensor([[True, False], [False, False]])
    road = torch.rand(2, ROAD_DIM)
    road[:, -2] = torch.tensor([1., 0.])
    scores = torch.tensor([[.8, 0.], [0., 0.]])
    logits = model(scene, crops, mask, road, scores)
    assert logits.shape == (2, 7) and torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2])).backward()
    assert model.scene[0][0].weight.grad is not None
    assert model.crop[0][0].weight.grad is not None
    assert model.road_mlp[0].weight.grad is not None
    model.eval()
    with torch.no_grad():
        missing = torch.zeros_like(mask)
        a = model(scene, crops, missing, road, torch.zeros_like(scores))
        b = model(scene, crops*100, missing, road, torch.zeros_like(scores))
    torch.testing.assert_close(a, b)


def test_global_only_ablation_has_no_extra_encoders():
    model = GeoFusion(7, pretrained=False, use_signs=False, use_road=False)
    assert model.crop is None and model.road_mlp is None
    assert model.head[0].in_features == 1280
