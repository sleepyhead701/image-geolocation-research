"""Parameter EMA and a single LoRA update for the full-training baseline."""

from contextlib import contextmanager
import os
from pathlib import Path

import torch


def atomic_checkpoint(path, state):
    """A failed quota write cannot truncate the previous checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def trainable_parameters(encoder, head):
    result = {"head." + k: p for k, p in head.named_parameters() if p.requires_grad}
    if encoder is not None:
        result.update({"encoder." + k: p for k, p in encoder.named_parameters() if p.requires_grad})
    return result


class ParameterEMA:
    """Matches AveragedModel(get_ema_avg_fn(decay)), including first-step copy."""

    def __init__(self, parameters, decay):
        if not 0 <= decay < 1:
            raise ValueError("Invalid EMA decay")
        self.decay = decay
        self.updates = 0
        self.shadow = {name: p.detach().clone() for name, p in parameters.items()}

    @torch.no_grad()
    def update(self, parameters):
        if parameters.keys() != self.shadow.keys():
            raise ValueError("EMA parameter names changed")
        for name, p in parameters.items():
            if self.updates == 0 or self.decay == 0:
                self.shadow[name].copy_(p)
            else:
                self.shadow[name].mul_(self.decay).add_(p, alpha=1 - self.decay)
        self.updates += 1

    def state_dict(self):
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.detach().cpu().clone() for k, v in self.shadow.items()},
        }

    @torch.no_grad()
    def load_state_dict(self, state):
        if state["decay"] != self.decay or state["shadow"].keys() != self.shadow.keys():
            raise ValueError("EMA resume configuration changed")
        for name, value in state["shadow"].items():
            self.shadow[name].copy_(value)
        self.updates = state["updates"]

    @contextmanager
    def apply(self, parameters):
        original = {k: p.detach().clone() for k, p in parameters.items()}
        try:
            with torch.no_grad():
                for name, p in parameters.items():
                    p.copy_(self.shadow[name])
            yield
        finally:
            with torch.no_grad():
                for name, p in parameters.items():
                    p.copy_(original[name])


def lora_deltas(adapters, config):
    """Materialize the scaled low-rank updates in float32."""
    prefixes = {k.removesuffix(".lora_a.weight") for k in adapters if k.endswith(".lora_a.weight")}
    expected = {
        prefix + suffix for prefix in prefixes for suffix in (".lora_a.weight", ".lora_b.weight")
    }
    if not prefixes or set(adapters) != expected:
        raise ValueError("Unexpected LoRA state")
    result = {}
    for prefix in sorted(prefixes):
        a, b = (
            adapters[prefix + suffix].detach().cpu().float()
            for suffix in (".lora_a.weight", ".lora_b.weight")
        )
        if a.shape[0] != config["rank"] or b.shape[1] != config["rank"]:
            raise ValueError("LoRA rank mismatch")
        result[prefix + ".weight"] = (b @ a) * (config["alpha"] / config["rank"])
    return result


@torch.no_grad()
def apply_deltas(model, deltas):
    """Apply once to a freshly loaded pretrained backbone; no LoRA modules remain."""
    if getattr(model, "_baseline_delta_applied", False) or any(
        ".lora_" in k for k, _ in model.named_parameters()
    ):
        raise ValueError("LoRA merge requires a pristine pretrained backbone")
    parameters = dict(model.named_parameters())
    if not deltas or any(
        name not in parameters or parameters[name].shape != delta.shape
        for name, delta in deltas.items()
    ):
        raise ValueError("Merged backbone schema changed")
    for name, delta in deltas.items():
        if not torch.isfinite(delta).all():
            raise ValueError("Invalid merged weight")
        parameters[name].add_(delta.to(parameters[name]))
    model._baseline_delta_applied = True
    model.requires_grad_(False).eval()
    return model
