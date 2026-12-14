"""LoRA fine-tuning with EMA and classifier retraining on the frozen encoder."""

import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from geobaseline.io import file_sha256, load_json, save_csv
from geobaseline.runtime import seed_everything
from .foundation_cache import RawImages, collate_images
from .foundation_train import CountryHead, classifier_loss, evaluate_head
from .ema import ParameterEMA, atomic_checkpoint, trainable_parameters
from .residual_cache import atomic_json
from .streetclip_adapt import adapted_state, encode_train, restore_adapters


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def start_run(directory, spec):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "spec.json").exists() and load_json(directory / "spec.json") != spec:
        raise ValueError("Full-data resume provenance changed")
    atomic_json(directory / "spec.json", spec)
    marker = directory / "training_complete.json"
    if marker.exists():
        result = load_json(marker)
        if (
            result["spec"] != spec
            or file_sha256(directory / "best.pt") != result["checkpoint_sha256"]
        ):
            raise ValueError("Completed full-data checkpoint changed")
        return result
    return None


def finish_run(directory, spec):
    chosen = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    result = {
        "spec": spec,
        "epoch": chosen["epoch"],
        "val_macro_f1": chosen["validation"]["macro_f1_supported"],
        "val_top1": chosen["validation"]["top1_accuracy"],
        "checkpoint_sha256": file_sha256(directory / "best.pt"),
    }
    atomic_json(directory / "training_complete.json", result)
    return result


def metric_rank(metric):
    return metric["macro_f1_supported"], metric["top1_accuracy"]


def fit_classifier(
    directory, seed, train, validation, labels, support, config, provenance, initial=None
):
    """Labels and priors come only from the supplied train tensor; no test input."""
    directory = Path(directory)
    x, y = train
    vx, vy = validation
    counts = torch.bincount(y, minlength=len(labels))
    if bool((counts <= 0).any()):
        raise ValueError("Classifier needs all classes in train")
    spec = {
        "seed": seed,
        "config": config,
        "provenance": provenance,
        "class_counts": counts.cpu().tolist(),
    }
    done = start_run(directory, spec)
    if done:
        return done
    seed_everything(seed, True)
    head = CountryHead(x.shape[1], len(labels)).to(x.device)
    if initial is not None:
        head.load_state_dict(initial)
    params = trainable_parameters(None, head)
    ema = ParameterEMA(params, config["ema_decay"])
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, config["epochs"], eta_min=config["lr"] * 0.1
    )
    history = []
    start = 1
    last = directory / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=x.device, weights_only=True)
        if state["spec"] != spec:
            raise ValueError("Classifier optimizer resume changed")
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        ema.load_state_dict(state["ema"])
        start = state["epoch"] + 1
        history = state["history"]
        best = tuple(state["best_rank"])
    else:
        metric = evaluate_head(head, vx, vy, labels, support)[0]
        best = metric_rank(metric)
        atomic_checkpoint(
            directory / "best.pt",
            {"head": cpu_state(head), "epoch": 0, "validation": metric, "spec": spec},
        )
    for epoch in range(start, config["epochs"] + 1):
        seed_everything(seed + epoch, True)
        head.train()
        total = 0.0
        for ids in torch.randperm(len(y), device=y.device).split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = classifier_loss(head(x[ids]), y[ids], "logit_adjusted", counts, config["tau"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid classifier loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            optimizer.step()
            ema.update(params)
            total += float(loss.detach()) * len(ids)
        with ema.apply(params):
            metric = evaluate_head(head, vx, vy, labels, support)[0]
            if metric_rank(metric) > best:
                best = metric_rank(metric)
                atomic_checkpoint(
                    directory / "best.pt",
                    {"head": cpu_state(head), "epoch": epoch, "validation": metric, "spec": spec},
                )
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(y),
                "val_macro_f1": metric_rank(metric)[0],
                "val_top1": metric_rank(metric)[1],
            }
        )
        schedule.step()
        atomic_checkpoint(
            last,
            {
                "head": cpu_state(head),
                "optimizer": optimizer.state_dict(),
                "scheduler": schedule.state_dict(),
                "ema": ema.state_dict(),
                "epoch": epoch,
                "spec": spec,
                "history": history,
                "best_rank": best,
            },
        )
        if epoch == 1 or epoch % 20 == 0:
            print({"stage": "lt_classifier", "seed": seed, **history[-1]}, flush=True)
    save_csv(directory / "history.csv", history, list(history[0]))
    return finish_run(directory, spec)


def lr_multiplier(step, total, config):
    warmup = min(
        max(config["warmup_min_steps"], int(config["warmup_fraction"] * total)), max(0, total - 1)
    )
    if step < warmup:
        return max(1e-6, step / max(1, warmup))
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    minimum = config["minimum_lr_fraction"]
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.inference_mode()
def extract_validation(
    model, head, processor, root, rows, labels, support, device, config, encode_fn
):
    if any(row["split"] != "val" for row in rows):
        raise ValueError("Expected validation records only")
    model.eval()
    head.eval()
    loader = DataLoader(
        RawImages(root, rows),
        batch_size=config["micro_batch"],
        shuffle=False,
        num_workers=config["workers"],
        collate_fn=collate_images,
    )
    values = torch.cat(
        [encode_fn(images, model, processor, device, (672, 294)) for images, _ in loader]
    )
    targets = torch.tensor([int(r["label_id"]) for r in rows], device=device)
    return evaluate_head(head, values, targets, labels, support)[0]


def fit_member(
    directory,
    seed,
    model,
    head,
    processor,
    root,
    train_rows,
    val_rows,
    labels,
    support,
    config,
    provenance,
    *,
    encode_fn=encode_train,
):
    """Epoch+optimizer-boundary resume, with EMA updated after successful steps."""
    directory = Path(directory)
    if any(r["split"] != "train" for r in train_rows) or any(r["split"] != "val" for r in val_rows):
        raise ValueError("Independent fine-tuning split violation")
    device = next(head.parameters()).device
    targets = torch.tensor([int(r["label_id"]) for r in train_rows], device=device)
    counts = torch.bincount(targets, minlength=len(labels))
    if bool((counts <= 0).any()):
        raise ValueError("Training set has missing classes")
    if config["effective_batch"] % config["micro_batch"]:
        raise ValueError("Micro batch must divide effective batch")
    spec = {
        "seed": seed,
        "config": config,
        "provenance": provenance,
        "class_counts": counts.cpu().tolist(),
    }
    done = start_run(directory, spec)
    if done:
        return done
    params = trainable_parameters(model, head)
    adapters = [p for p in model.parameters() if p.requires_grad]
    if not adapters:
        raise ValueError("LoRA parameters are absent")
    optimizer = torch.optim.AdamW(
        [
            {
                "params": head.parameters(),
                "lr": config["lr_head"],
                "weight_decay": config["weight_decay_head"],
            },
            {
                "params": adapters,
                "lr": config["lr_lora"],
                "weight_decay": config["weight_decay_lora"],
            },
        ]
    )
    total = math.ceil(len(train_rows) / config["effective_batch"]) * config["epochs"]
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, total, config)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = ParameterEMA(params, config["ema_decay"])
    epoch, offset, steps, loss_sum, history = 1, 0, 0, 0.0, []
    last = directory / "last.pt"

    def current():
        return {
            "head": cpu_state(head),
            "adapters": adapted_state(model),
            "spec": spec,
            "epoch": epoch,
            "offset": offset,
            "steps": steps,
            "loss_sum": loss_sum,
            "history": history,
            "best_rank": best,
            "optimizer": optimizer.state_dict(),
            "scheduler": schedule.state_dict(),
            "scaler": scaler.state_dict(),
            "ema": ema.state_dict(),
        }

    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["spec"] != spec:
            raise ValueError("LoRA optimizer resume changed")
        head.load_state_dict(state["head"])
        restore_adapters(model, state["adapters"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        ema.load_state_dict(state["ema"])
        epoch, offset, steps, loss_sum, history, best = (
            state[k] for k in ("epoch", "offset", "steps", "loss_sum", "history", "best_rank")
        )
        best = tuple(best)
    else:
        metric = extract_validation(
            model, head, processor, root, val_rows, labels, support, device, config, encode_fn
        )
        best = metric_rank(metric)
        atomic_checkpoint(
            directory / "best.pt",
            {
                "head": cpu_state(head),
                "adapters": adapted_state(model),
                "epoch": 0,
                "validation": metric,
                "spec": spec,
                "ema_updates": 0,
            },
        )
        atomic_checkpoint(last, current())
    while epoch <= config["epochs"]:
        seed_everything(seed + epoch, True)
        if offset % config["effective_batch"] and offset != len(train_rows):
            raise ValueError("LoRA resume must be at an optimizer boundary")
        order = torch.randperm(len(train_rows)).tolist()
        batches = [
            order[i : i + config["micro_batch"]]
            for i in range(offset, len(train_rows), config["micro_batch"])
        ]
        loader = DataLoader(
            RawImages(root, train_rows),
            batch_sampler=batches,
            num_workers=config["workers"],
            collate_fn=collate_images,
        )
        model.eval()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        began = time.monotonic()
        for images, indices in loader:
            ids = torch.tensor(indices, device=device)
            features = encode_fn(images, model, processor, device, (672, 294))
            loss = classifier_loss(
                head(features), targets[ids], "logit_adjusted", counts, config["tau"]
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid LoRA loss")
            block = offset // config["effective_batch"] * config["effective_batch"]
            denominator = min(config["effective_batch"], len(train_rows) - block)
            scaler.scale(loss * len(ids) / denominator).backward()
            offset += len(ids)
            loss_sum += float(loss.detach()) * len(ids)
            if offset == block + denominator:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(list(params.values()), 5.0)
                previous = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous:
                    ema.update(params)
                    schedule.step()
                    steps += 1
                optimizer.zero_grad(set_to_none=True)
                if steps % config["checkpoint_steps"] == 0:
                    atomic_checkpoint(last, current())
                    print(
                        {
                            "stage": "lt_lora_progress",
                            "seed": seed,
                            "epoch": epoch,
                            "images": offset,
                            "total": len(train_rows),
                            "optimizer_steps": steps,
                        },
                        flush=True,
                    )
        with ema.apply(params):
            metric = extract_validation(
                model, head, processor, root, val_rows, labels, support, device, config, encode_fn
            )
            if metric_rank(metric) > best:
                best = metric_rank(metric)
                atomic_checkpoint(
                    directory / "best.pt",
                    {
                        "head": cpu_state(head),
                        "adapters": adapted_state(model),
                        "epoch": epoch,
                        "validation": metric,
                        "spec": spec,
                        "ema_updates": ema.updates,
                    },
                )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / len(train_rows),
                "val_macro_f1": metric_rank(metric)[0],
                "val_top1": metric_rank(metric)[1],
                "optimizer_steps": steps,
                "ema_updates": ema.updates,
                "seconds": time.monotonic() - began,
            }
        )
        epoch += 1
        offset = 0
        loss_sum = 0.0
        atomic_checkpoint(last, current())
        save_csv(directory / "history.csv", history, list(history[0]))
        print({"stage": "lt_lora_epoch", "seed": seed, **history[-1]}, flush=True)
    return finish_run(directory, spec)
