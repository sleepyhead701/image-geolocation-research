"""Run all learned stages on a tiny local CLIP without downloading any weights."""

import numpy as np
import pytest
import torch
from PIL import Image
from geobaseline.io import file_sha256, load_json
from geofusion import full_train as train
from geofusion.full_model import read_pair, predict_batch, check_protocol
from geofusion.residual_cache import atomic_json


def test_full_train_and_restore(tmp_path, monkeypatch):
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

    torch.manual_seed(406)
    device = torch.device("cpu")
    native = tmp_path / "model"
    cfg = CLIPVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=336,
        patch_size=42,
        projection_dim=768,
    )
    model = CLIPVisionModelWithProjection(cfg).eval()
    model.save_pretrained(native)
    processor = CLIPImageProcessor()
    processor.save_pretrained(native)
    labels = load_json(train.SPLIT / "labels.json")
    support = [{"train": 1, "unique_images": 2, "label": name} for name in labels]
    images = tmp_path / "data/compressed_dataset"
    images.mkdir(parents=True)
    rows = []
    pictures = []
    for i in range(132):
        image = Image.new("RGB", (57, 27), ((i * 3) % 256, (i * 7) % 256, (i * 47) % 256))
        pictures.append(image)
        path = images / f"{i}.png"
        image.save(path)
        rows.append(
            dict(
                label_id=str(i % 124),
                label=labels[i % 124],
                relative_path=path.name,
                split="train" if i < 124 else "val",
                sha256=file_sha256(path),
            )
        )
    # No file exists for this test record. The training path must not decode it.
    rows.append(
        dict(label_id="0", label=labels[0], relative_path="heldout.png", split="test", sha256="")
    )
    cache = tmp_path / "cache/streetclip672"
    cache.mkdir(parents=True)
    with torch.no_grad():
        x = train.encode_train(pictures[:8], model, processor, device, (672, 294))
    fake = np.zeros((len(rows), 768), dtype=np.float32)
    fake[:8] = x.numpy()
    fake[8:, 0] = 1
    np.save(cache / "features.npy", fake)
    atomic_json(cache / "paths.json", [r["relative_path"] for r in rows])
    atomic_json(
        cache / "complete.json",
        {
            "spec": {
                "manifest_sha256": train.MANIFEST,
                "weights": train.CONFIG["pretrained"],
                "view": {"canvas_width_height": [672, 294]},
            },
            "sha256": {file: file_sha256(cache / file) for file in ["features.npy", "paths.json"]},
        },
    )
    monkeypatch.setattr(train, "verify_split", lambda _: (labels, rows, support, {}))
    monkeypatch.setattr(train, "native_model", lambda _: native)
    for stage in ("warmup", "finetune", "classifier", "reranker"):
        monkeypatch.setitem(train.CONFIG[stage], "epochs", 1)
    monkeypatch.setitem(train.CONFIG["finetune"], "workers", 0)
    result = train.train_seed(tmp_path, None, 406, device)
    out = tmp_path / "runs/full_train/seed_406"
    assert not result["test_evaluated"] and not (out / "test").exists()
    assert train.train_seed(tmp_path, None, 406, device) == result
    pair = read_pair(out / "base.pt", out / "uniform.pt", device, seed=406)
    model, processor = pair.encoder(native, device)
    ids, values = predict_batch(pair, model, processor, pictures[:2], device)
    assert ids.shape == values.shape == (2, 5) and torch.isfinite(values).all()
    with pytest.raises(ValueError, match="reference hashes"):
        read_pair(out / "base.pt", out / "uniform.pt", device, reference=True)
    with pytest.raises(ValueError, match="seed mismatch"):
        read_pair(out / "base.pt", out / "uniform.pt", device, seed=407)
    dense = torch.load(out / "uniform.pt", map_location="cpu", weights_only=True)
    dense["base_sha256"] = "0" * 64
    torch.save(dense, out / "wrong.pt")
    with pytest.raises(ValueError, match="different base"):
        read_pair(out / "base.pt", out / "wrong.pt", device)


def test_protocol_rejects_inconsistent_candidate_config():
    with pytest.raises(ValueError, match="Top-10"):
        check_protocol(dict(train.CONFIG, candidate_count=5))
