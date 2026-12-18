"""Explicit training extensions without discarding optimizer or stopping history."""
from __future__ import annotations

import math

import torch


def resume_config(config, checkpoint, max_epochs=None, patience=None):
    """Validate the original config before applying the two allowed overrides."""
    if checkpoint is None:
        if max_epochs is not None or patience is not None:
            raise ValueError("Training extension options require --resume.")
        return config.copy()
    if checkpoint["config"] != config:
        raise ValueError("Resume requires the checkpoint configuration before explicit overrides.")
    result = config.copy()
    if max_epochs is not None:
        if not isinstance(max_epochs, int) or max_epochs < config["epochs"]:
            raise ValueError("--extend-epochs must be at least the checkpoint's maximum epochs.")
        result["epochs"] = max_epochs
    if patience is not None:
        if not isinstance(patience, int) or patience < 1:
            raise ValueError("--resume-patience must be a positive integer.")
        result["patience"] = patience
    return result


def restore_schedule(optimizer, scheduler, checkpoint, config):
    """Restore a schedule, or append a continuous cosine tail on first extension.

    Checkpoints are saved after scheduler.step(), so optimizer.lr is already the
    rate for the next epoch. Subsequent resumes load this tail without restarting.
    A completed original cosine can have zero LR; only then use 1% of the
    configured initial rate to allow further learning.
    """
    extensions = list(checkpoint.get("training_extensions", []))
    old_limit = checkpoint["config"]["epochs"]
    if config["epochs"] == old_limit:
        scheduler.load_state_dict(checkpoint["scheduler"])
        return scheduler, extensions
    completed = checkpoint["epoch"] + 1
    remaining = config["epochs"] - completed
    if remaining <= 0:
        raise ValueError("An extension must leave at least one epoch to train.")
    current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    initial_lrs = [config["lr_backbone"], config["lr_head"]]
    if len(current_lrs) != len(initial_lrs):
        raise ValueError("Expected backbone and classifier optimizer groups.")
    if any(not math.isfinite(rate) or rate < 0 for rate in current_lrs):
        raise ValueError("Checkpoint contains an invalid learning rate.")
    start_lrs = [rate if rate > 0 else float(initial) * 0.01
                 for rate, initial in zip(current_lrs, initial_lrs)]
    for group, rate in zip(optimizer.param_groups, start_lrs):
        group["lr"] = rate
        group["initial_lr"] = rate
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=remaining, eta_min=0.0)
    extensions.append({
        "after_epoch": completed, "previous_max_epochs": old_limit,
        "max_epochs": config["epochs"], "patience": config["patience"],
        "policy": "cosine_from_checkpoint_lr", "remaining_epochs": remaining,
        "checkpoint_lrs": current_lrs, "start_lrs": start_lrs, "eta_min": 0.0,
        "zero_lr_fallback_fraction": 0.01,
        "bad_epochs_carried": checkpoint["bad_epochs"],
    })
    return scheduler, extensions
