import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_avg_fn

from geobaseline.io import file_sha256
from geofusion.foundation_train import CountryHead, classifier_loss
from geofusion import ema as weights, ema_train as training
from geofusion.streetclip_adapt import LoRALinear, attach_lora, adapted_state


def test_ema_matches_official_pytorch_and_restores_after_error():
    torch.manual_seed(1)
    model = nn.Linear(3, 2)
    parameters = dict(model.named_parameters())
    ours = weights.ParameterEMA(parameters, 0.99)
    official = AveragedModel(model, avg_fn=get_ema_avg_fn(0.99))
    for _ in range(4):
        with torch.no_grad():
            for value in model.parameters():
                value.add_(torch.randn_like(value))
        ours.update(parameters)
        official.update_parameters(model)
    for name, value in official.module.named_parameters():
        torch.testing.assert_close(ours.shadow[name], value)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(RuntimeError):
        with ours.apply(parameters):
            for name, value in parameters.items():
                torch.testing.assert_close(value, ours.shadow[name])
            raise RuntimeError("validation failed")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    resumed = weights.ParameterEMA(parameters, 0.99)
    resumed.load_state_dict(ours.state_dict())
    resumed.update(parameters)
    ours.update(parameters)
    for name in parameters:
        torch.testing.assert_close(resumed.shadow[name], ours.shadow[name], atol=0, rtol=0)


def test_lora_merge_matches_real_hf_vision():
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    torch.manual_seed(2)
    cfg = CLIPVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
        projection_dim=8,
    )
    pretrained = CLIPVisionModelWithProjection(cfg).eval()
    lora = {"rank": 2, "alpha": 4, "last_blocks": 2}
    pixels = torch.randn(2, 3, 28, 28)
    for index in range(2):
        model = copy.deepcopy(pretrained)
        params = attach_lora(model, lora)
        with torch.no_grad():
            for name, value in params.items():
                value.add_(torch.randn_like(value) * 0.1)
        delta = weights.lora_deltas(adapted_state(model), lora)
        merged = weights.apply_deltas(copy.deepcopy(pretrained), delta)
        torch.testing.assert_close(
            model(pixels).image_embeds, merged(pixels).image_embeds, atol=1e-6, rtol=1e-5
        )
        assert all(not p.requires_grad for p in merged.parameters())
        assert not any(isinstance(m, LoRALinear) for m in merged.modules())
        with pytest.raises(ValueError, match="pristine"):
            weights.apply_deltas(merged, delta)


def test_logit_adjustment_matches_official_loss_and_uses_supplied_subset_prior():
    torch.manual_seed(3)
    logits = torch.randn(5, 3, requires_grad=True)
    target = torch.tensor([0, 1, 2, 1, 2])
    counts = torch.tensor([64, 3, 1])
    actual = classifier_loss(logits, target, "logit_adjusted", counts, 1.0)
    expected = F.cross_entropy(logits + torch.log(counts / counts.sum()), target)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(
        actual, classifier_loss(logits, target, "logit_adjusted", [8407, 3, 1], 1.0)
    )


def test_atomic_quota_failure_keeps_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    weights.atomic_checkpoint(path, {"epoch": 1})
    before = file_sha256(path)

    def fail(*args):
        raise OSError(122, "Disk quota exceeded")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        weights.atomic_checkpoint(path, {"epoch": 2})
    assert file_sha256(path) == before and not path.with_suffix(".pt.tmp").exists()


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = LoRALinear(nn.Linear(3, 8), rank=2, alpha=4)

    def forward(self, x):
        return F.normalize(self.proj(x), dim=1)


def tiny_encode(images, model, *args):
    x = torch.from_numpy(
        np.stack([np.asarray(im, dtype=np.float32).mean((0, 1)) / 255.0 for im in images])
    )
    return model(x)


def test_independent_member_exact_resume_with_ema_and_frozen_base(tmp_path, monkeypatch):
    from PIL import Image

    root = tmp_path / "images"
    root.mkdir()
    rows = []
    for split, n in [("train", 30), ("val", 12)]:
        for i in range(n):
            path = root / f"{split}_{i}.png"
            Image.new("RGB", (12, 8), ((i * 31) % 255, (i * 47) % 255, (i * 59) % 255)).save(path)
            rows.append(
                {
                    "relative_path": path.name,
                    "split": split,
                    "label_id": i % 6,
                    "sha256": file_sha256(path),
                }
            )
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    labels = [str(i) for i in range(6)]
    support = [{"label": label, "train": "5", "unique_images": "7"} for label in labels]
    cfg = {
        "epochs": 2,
        "effective_batch": 8,
        "micro_batch": 2,
        "workers": 0,
        "lr_head": 0.001,
        "lr_lora": 0.001,
        "weight_decay_head": 0.0001,
        "weight_decay_lora": 0.0,
        "tau": 1.0,
        "ema_decay": 0.99,
        "warmup_min_steps": 2,
        "warmup_fraction": 0.01,
        "minimum_lr_fraction": 0.1,
        "checkpoint_steps": 1,
    }

    def make():
        torch.manual_seed(6)
        return TinyEncoder(), CountryHead(8, 6)

    model, head = make()
    base = copy.deepcopy(model.proj.base.state_dict())
    args = (406, model, head, None, root, train, val, labels, support, cfg, {"split": "fixed"})
    training.fit_member(tmp_path / "full", *args, encode_fn=tiny_encode)
    for name, value in model.proj.base.state_dict().items():
        torch.testing.assert_close(value, base[name], atol=0, rtol=0)
    model, head = make()
    save = training.atomic_checkpoint

    def interrupt(path, state):
        save(path, state)
        if Path(path).name == "last.pt" and state["epoch"] == 1 and state["offset"] == 8:
            raise RuntimeError("power failure")

    monkeypatch.setattr(training, "atomic_checkpoint", interrupt)
    args = (406, model, head, None, root, train, val, labels, support, cfg, {"split": "fixed"})
    with pytest.raises(RuntimeError, match="power failure"):
        training.fit_member(tmp_path / "resume", *args, encode_fn=tiny_encode)
    monkeypatch.setattr(training, "atomic_checkpoint", save)
    model, head = make()
    training.fit_member(
        tmp_path / "resume",
        406,
        model,
        head,
        None,
        root,
        train,
        val,
        labels,
        support,
        cfg,
        {"split": "fixed"},
        encode_fn=tiny_encode,
    )
    a = torch.load(tmp_path / "full/last.pt", weights_only=True)
    b = torch.load(tmp_path / "resume/last.pt", weights_only=True)
    assert a["steps"] == b["steps"] == 8 and a["ema"]["updates"] == b["ema"]["updates"]
    for field in ("head", "adapters"):
        for name in a[field]:
            torch.testing.assert_close(a[field][name], b[field][name], atol=0, rtol=0)
    for name in a["ema"]["shadow"]:
        torch.testing.assert_close(
            a["ema"]["shadow"][name], b["ema"]["shadow"][name], atol=0, rtol=0
        )


def test_classifier_retraining_exact_resume_uses_full_train_prior(tmp_path, monkeypatch):
    torch.manual_seed(7)
    x = F.normalize(torch.randn(25, 8), dim=1)
    y = torch.arange(25) % 6
    vx = x[:12]
    vy = y[:12]
    labels = list("abcdef")
    support = [{"label": label, "train": "4", "unique_images": "10"} for label in labels]
    cfg = {
        "epochs": 3,
        "batch_size": 8,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "tau": 1.0,
        "ema_decay": 0.99,
    }
    args = (406, (x, y), (vx, vy), labels, support, cfg, {"frozen_backbone": "fixed"})
    training.fit_classifier(tmp_path / "full", *args)
    save = training.atomic_checkpoint

    def interrupt(path, state):
        save(path, state)
        if Path(path).name == "last.pt" and state["epoch"] == 1:
            raise RuntimeError("classifier interrupted")

    monkeypatch.setattr(training, "atomic_checkpoint", interrupt)
    with pytest.raises(RuntimeError):
        training.fit_classifier(tmp_path / "resume", *args)
    monkeypatch.setattr(training, "atomic_checkpoint", save)
    result = training.fit_classifier(tmp_path / "resume", *args)
    assert result["spec"]["class_counts"] == [5, 4, 4, 4, 4, 4]
    for filename in ("best.pt", "last.pt"):
        a = torch.load(tmp_path / "full" / filename, weights_only=True)
        b = torch.load(tmp_path / "resume" / filename, weights_only=True)
        for key in a["head"]:
            torch.testing.assert_close(a["head"][key], b["head"][key], atol=0, rtol=0)
