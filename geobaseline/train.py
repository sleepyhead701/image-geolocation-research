from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler

from .data import EvaluationShardSampler, StreetDataset, class_weights
from .evaluation import evaluate
from .io import load_json, load_prepared, save_csv, save_json
from .model import build_model, set_phase, set_training_mode
from .preprocessing import PREPROCESSING_VERSION
from .resume import restore_schedule, resume_config
from .runtime import barrier, cleanup, seed_everything, seed_worker, setup

DEFAULT_CONFIG = {
    "architecture": "efficientnet_b0", "pretrained": True, "seed": 406, "epochs": 20,
    "head_only_epochs": 2, "batch_size": 32, "accumulation_steps": 1, "num_workers": 2,
    "width": 512, "height": 256, "mask_ui": True, "brightness": 0.1, "contrast": 0.1,
    "lr_head": 1e-3, "lr_backbone": 1e-4, "weight_decay": 1e-4,
    "class_balance": "sqrt_inverse", "max_weight_ratio": 10.0, "freeze_batchnorm": True,
    "amp": True, "amp_initial_scale": 1024.0, "gradient_clip": 1.0, "patience": 5, "deterministic": False,
}


def load_config(path):
    supplied = load_json(path)
    unknown = set(supplied) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    config = DEFAULT_CONFIG | supplied
    for key in ("epochs", "batch_size", "accumulation_steps", "width", "height", "patience"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if config["head_only_epochs"] < 0 or config["num_workers"] < 0:
        raise ValueError("head_only_epochs and num_workers must be nonnegative.")
    return config


def train_epoch(wrapped, model, loader, optimizer, scaler, weights, device, config, head_only, max_batches=None):
    set_training_mode(model, head_only, config["freeze_batchnorm"])
    batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    if batches < 1:
        raise ValueError("No training batches.")
    accumulation = config["accumulation_steps"]
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    optimizer.zero_grad(set_to_none=True)
    for step, (images, targets, _) in enumerate(loader):
        if step >= batches:
            break
        window_start = (step // accumulation) * accumulation
        window_size = min(accumulation, batches - window_start)
        window_samples = sum(min(loader.batch_size, len(loader.sampler) - index * loader.batch_size)
                             for index in range(window_start, window_start + window_size))
        update = (step + 1) % accumulation == 0 or step + 1 == batches
        synchronize = nullcontext() if update or not isinstance(wrapped, DDP) else wrapped.no_sync()
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with synchronize:
            with torch.autocast(device.type, dtype=torch.float16, enabled=config["amp"] and device.type == "cuda"):
                logits = wrapped(images)
                # Mean over samples, not a per-rank normalized weighted CE.
                # Equal-sized DDP batches then match the global weighted objective.
                per_sample = F.cross_entropy(logits.float(), targets, reduction="none")
                loss = (per_sample * weights[targets]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss. Try a smaller learning rate or disable AMP for diagnosis.")
            scaler.scale(loss * targets.numel() / window_samples).backward()
        if update:
            old_scale = scaler.get_scale()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            scaler.step(optimizer)
            scaler.update()
            totals[2 if scaler.get_scale() >= old_scale else 3] += 1
            optimizer.zero_grad(set_to_none=True)
        totals[0] += loss.detach().double() * targets.numel()
        totals[1] += targets.numel()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == batches:
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(f"  batch {step + 1}/{batches} weighted_loss={loss.item():.4f}", flush=True)
    if dist.is_initialized():
        dist.all_reduce(totals)
    world = dist.get_world_size() if dist.is_initialized() else 1
    return {"loss": (totals[0] / totals[1]).item(),
            "optimizer_steps": int(totals[2].item() / world),
            "skipped_amp_steps": int(totals[3].item() / world)}


def save_checkpoint(path, state):
    # A complete last checkpoint survives interruption during the next write.
    temporary = Path(str(path) + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run(args):
    config = load_config(args.config)
    device, rank, world = setup(args.device)
    try:
        torch.set_num_threads(max(1, args.cpu_threads))
        seed_everything(config["seed"], config["deterministic"])
        labels, records, support, summary = load_prepared(args.prepared)
        train_records = [r for r in records if r["split"] == "train"]
        val_records = [r for r in records if r["split"] == "val"]
        if not val_records:
            raise ValueError("No independent validation images. Supply more groups/data before model selection.")
        output = Path(args.output)
        resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
        if resume:
            if resume["manifest_sha256"] != summary["manifest_sha256"] or resume["labels"] != labels:
                raise ValueError("Resume checkpoint uses another split/label mapping.")
            if resume["preprocessing_version"] != PREPROCESSING_VERSION:
                raise ValueError("Resume requires the same preprocessing.")
            if resume["world_size"] != world:
                raise ValueError("Resume with the original world size to preserve effective batch/sampling.")
            if bool(resume.get("smoke_run")) != bool(args.max_train_batches or args.max_val_batches):
                raise ValueError("Cannot resume a smoke run as a full experiment or vice versa.")
        config = resume_config(config, resume, getattr(args, "extend_epochs", None),
                               getattr(args, "resume_patience", None))
        if rank == 0:
            if output.exists() and any(output.iterdir()) and not resume:
                raise ValueError("Run output is not empty. Use --resume or a new output directory.")
            if resume and output.resolve() != Path(args.resume).resolve().parent:
                raise ValueError("Resume into the checkpoint's original run directory.")
            output.mkdir(parents=True, exist_ok=True)
            save_json(output / "config.json", config)
            save_json(output / "labels.json", labels)
            save_json(output / "environment.json", {
                "python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
                "cuda_runtime": torch.version.cuda, "world_size": world,
                "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "manifest_sha256": summary["manifest_sha256"],
                "smoke_run": bool(args.max_train_batches or args.max_val_batches),
            })
            print(f"Device={device}, processes={world}, labels={len(labels)}, effective batch="
                  f"{config['batch_size'] * world * config['accumulation_steps']}", flush=True)
        barrier()
        # Only rank zero may download weights; other ranks read the completed cache.
        pretrained = config["pretrained"] and resume is None
        model = None
        if rank == 0:
            model = build_model(len(labels), pretrained, config["architecture"])
        barrier()
        if rank != 0:
            model = build_model(len(labels), pretrained, config["architecture"])
        model = model.to(device)
        if resume:
            model.load_state_dict(resume["model"])
        optimizer = torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": config["lr_backbone"]},
            {"params": model.classifier.parameters(), "lr": config["lr_head"]},
        ], weight_decay=config["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
        scaler = torch.amp.GradScaler("cuda", init_scale=config["amp_initial_scale"],
                                     enabled=config["amp"] and device.type == "cuda")
        start_epoch, best_score, bad_epochs, history = 0, -1.0, 0, []
        training_extensions = []
        if resume:
            optimizer.load_state_dict(resume["optimizer"])
            scheduler, training_extensions = restore_schedule(optimizer, scheduler, resume, config)
            scaler.load_state_dict(resume["scaler"])
            start_epoch, best_score = resume["epoch"] + 1, resume["best_score"]
            bad_epochs, history = resume["bad_epochs"], resume["history"]
            if rank == 0:
                plan = {"completed_epochs": start_epoch, "max_epochs": config["epochs"],
                        "patience": config["patience"], "bad_epochs_carried": bad_epochs,
                        "next_lrs": [group["lr"] for group in optimizer.param_groups],
                        "training_extensions": training_extensions}
                save_json(output / "resume_plan.json", plan)
                print("Resume plan: " + json.dumps(plan), flush=True)
        train_dataset = StreetDataset(args.data_root, train_records, config, training=True)
        val_dataset = StreetDataset(args.data_root, val_records, config)
        sampler = DistributedSampler(train_dataset, world, rank, shuffle=True, seed=config["seed"])
        generator = torch.Generator()
        train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], sampler=sampler,
                                  num_workers=config["num_workers"], pin_memory=device.type == "cuda",
                                  worker_init_fn=seed_worker, generator=generator)
        val_loader = DataLoader(val_dataset, batch_size=config["batch_size"],
                                sampler=EvaluationShardSampler(val_dataset, rank, world),
                                num_workers=config["num_workers"], pin_memory=device.type == "cuda",
                                worker_init_fn=seed_worker)
        weights = class_weights([int(r["train"]) for r in support], config["class_balance"], config["max_weight_ratio"]).to(device)
        if rank == 0:
            save_csv(output / "class_weights.csv", [{"label": label, "train_count": int(support[i]["train"]),
                      "weight": float(weights[i].item())} for i, label in enumerate(labels)], ["label", "train_count", "weight"])
        wrapped, previous_phase = None, None
        for epoch in range(start_epoch, config["epochs"]):
            if bad_epochs >= config["patience"]:
                if rank == 0:
                    print(f"Early stopping: {bad_epochs} consecutive epochs without improvement.", flush=True)
                break
            # Epoch-boundary resume does not depend on worker RNG from earlier epochs.
            seed_everything(config["seed"] + epoch * world + rank, config["deterministic"])
            generator.manual_seed(config["seed"] + epoch * world + rank)
            sampler.set_epoch(epoch)
            head_only = epoch < config["head_only_epochs"]
            if previous_phase != head_only:
                barrier()
                wrapped = None  # Rebuild DDP's reducer when backbone parameters unfreeze.
                set_phase(model, head_only)
                wrapped = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                              broadcast_buffers=False) if world > 1 else model
                previous_phase = head_only
            if rank == 0:
                print(f"Epoch {epoch + 1}/{config['epochs']} ({'head only' if head_only else 'fine tune'})", flush=True)
            started = time.perf_counter()
            lr_head = optimizer.param_groups[1]["lr"]
            loss = train_epoch(wrapped, model, train_loader, optimizer, scaler, weights, device, config,
                               head_only, args.max_train_batches)
            metrics, _, _, _ = evaluate(model, val_loader, device, labels, support, config["amp"],
                                        max_batches=args.max_val_batches)
            score = metrics["macro_f1_supported"]
            improved = score > best_score
            best_score, bad_epochs = (score, 0) if improved else (best_score, bad_epochs + 1)
            scheduler.step()
            entry = {"epoch": epoch + 1, "phase": "head" if head_only else "fine_tune",
                     "train_weighted_loss": loss["loss"], "optimizer_steps": loss["optimizer_steps"],
                     "skipped_amp_steps": loss["skipped_amp_steps"], "grad_scale": scaler.get_scale(),
                     "val_nll": metrics["unweighted_nll"],
                     "val_macro_f1_supported": score, "val_top1": metrics["top1_accuracy"],
                     "val_top3": metrics["top3_accuracy"], "val_top5": metrics["top5_accuracy"],
                     "val_evaluated_labels": metrics["evaluated_labels"],
                     "lr_head": lr_head, "seconds": time.perf_counter() - started}
            history.append(entry)
            if rank == 0:
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                         "best_score": best_score, "bad_epochs": bad_epochs, "history": history,
                         "config": config, "labels": labels, "world_size": world,
                         "manifest_sha256": summary["manifest_sha256"],
                         "preprocessing_version": PREPROCESSING_VERSION,
                         "smoke_run": bool(args.max_train_batches or args.max_val_batches),
                         "torch_version": str(torch.__version__),
                         "training_extensions": training_extensions}
                save_checkpoint(output / "last.pt", state)
                if improved:
                    save_checkpoint(output / "best.pt", state)
                save_json(output / "history.json", history)
                save_csv(output / "history.csv", history, list(entry))
                save_json(output / "last_validation.json", metrics)
                print(json.dumps(entry), flush=True)
            barrier()
        if rank == 0:
            print(f"Training finished. Best validation Macro-F1={best_score:.4f}. Test remains untouched.", flush=True)
    finally:
        cleanup()


def main():
    parser = argparse.ArgumentParser(description="Train the 124-label baseline with one GPU or torchrun DDP.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--config", default="configs/t4x2.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--extend-epochs", type=int,
                        help="Explicitly extend a resumed run; append a cosine tail from its current LR")
    parser.add_argument("--resume-patience", type=int,
                        help="Set patience on resume, preserving the existing non-improvement count")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--max-train-batches", type=int, help="Smoke check only; checkpoint is marked as smoke")
    parser.add_argument("--max-val-batches", type=int, help="Smoke check only; validation is marked partial")
    args = parser.parse_args()
    if (args.max_train_batches is not None and args.max_train_batches < 1) or (args.max_val_batches is not None and args.max_val_batches < 1):
        parser.error("Smoke batch limits must be positive.")
    run(args)


if __name__ == "__main__":
    main()
