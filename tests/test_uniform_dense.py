import json
import numpy as np
from PIL import Image
import pytest
import torch
from geobaseline.io import file_sha256
from geofusion.foundation_train import CountryHead
from geofusion.uniform_dense import dense_readout, build_cache, valid_patch_mask


def test_valid_patches_exclude_padding_and_interface():
    mask = valid_patch_mask((1536, 662), (21, 48))
    assert mask.shape == (21, 48)
    assert mask[10, 23] and not mask[-1, -1] and not mask[0, -1]
    square = valid_patch_mask((600, 600), (21, 48))
    assert not square[:, 0].any() and square[10, 24]


def test_value_readout_preserves_cls_and_removes_hooks():
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    torch.manual_seed(406)
    cfg = CLIPVisionConfig(
        hidden_size=24,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
        projection_dim=8,
    )
    model = CLIPVisionModelWithProjection(cfg).eval()
    pixels = torch.randn(2, 3, 28, 56)
    sizes = [(150, 70), (120, 80)]
    with pytest.raises(ValueError, match="Freeze"):
        dense_readout(model, pixels, sizes)
    model.requires_grad_(False)
    values = dense_readout(model, pixels, sizes)
    assert values["dense"].shape == (2, 1, 8)
    np.testing.assert_allclose(np.linalg.norm(values["dense"], axis=-1), 1.0, atol=1e-6)
    layer = model.vision_model.encoder.layers[-1].layer_norm1
    assert not layer._forward_hooks and not layer._forward_pre_hooks
    out = model(pixel_values=pixels, interpolate_pos_encoding=True)
    np.testing.assert_allclose(
        values["global"], torch.nn.functional.normalize(out.image_embeds).numpy(), atol=1e-6
    )
    with pytest.raises(ValueError):
        dense_readout(model, pixels, [(0, 70), (120, 80)])
    assert not layer._forward_hooks and not layer._forward_pre_hooks


def test_dense_cache_resumes_without_labels_and_rejects_corruption(tmp_path, monkeypatch):
    import geofusion.uniform_dense as task

    images = tmp_path / "images"
    images.mkdir()
    records = []
    for i in range(5):
        p = images / f"{i}.png"
        Image.new("RGB", (50, 30), (i + 1, 10, 30)).save(p)
        records.append(
            {
                "relative_path": p.name,
                "sha256": file_sha256(p),
                "label": "must_not_enter_attribution",
                "label_id": 123,
            }
        )
    gx = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (5, 1))
    head = CountryHead(3, 6).eval().requires_grad_(False)
    calls = []

    class CheckedImages(task.RawImages):
        def __init__(self, root, rows):
            assert all(set(r) == {"relative_path", "sha256"} for r in rows)
            super().__init__(root, rows)

    monkeypatch.setattr(task, "RawImages", CheckedImages)

    def fake(images, *args):
        calls.append(len(images))
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return {"global": gx[: len(images)], "dense": gx[: len(images), None]}

    monkeypatch.setattr(task, "encode_batch", fake)
    spec = {"seed": 406, "split": "train", "mode": "uniform_dense"}
    with pytest.raises(RuntimeError, match="interrupted"):
        build_cache(
            tmp_path / "cache",
            records,
            images,
            None,
            None,
            head,
            torch.device("cpu"),
            spec,
            gx,
            batch_size=2,
            workers=0,
        )
    assert json.loads((tmp_path / "cache/progress.json").read_text())["completed"] == 2
    monkeypatch.setattr(
        task, "encode_batch", lambda im, *a: {"global": gx[: len(im)], "dense": gx[: len(im), None]}
    )
    build_cache(
        tmp_path / "cache",
        records,
        images,
        None,
        None,
        head,
        torch.device("cpu"),
        spec,
        gx,
        batch_size=2,
        workers=0,
    )
    np.testing.assert_array_equal(np.load(tmp_path / "cache/dense.npy"), gx[:, None])
    with pytest.raises(ValueError, match="specification changed"):
        build_cache(
            tmp_path / "cache",
            records,
            images,
            None,
            None,
            head,
            torch.device("cpu"),
            dict(spec, seed=407),
            gx,
            workers=0,
        )
    damaged = np.load(tmp_path / "cache/dense.npy", mmap_mode="r+")
    damaged[0, 0, 0] = 0.5
    damaged.flush()
    with pytest.raises(ValueError, match="checksum changed"):
        build_cache(
            tmp_path / "cache",
            records,
            images,
            None,
            None,
            head,
            torch.device("cpu"),
            spec,
            gx,
            workers=0,
        )
