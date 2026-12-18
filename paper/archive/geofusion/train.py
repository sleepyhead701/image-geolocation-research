"""Single-GPU fusion training with fixed split, atomic resume and held-out evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from geobaseline.data import class_weights
from geobaseline.evaluation import export_report
from geobaseline.io import load_prepared, save_json, save_csv, file_sha256
from geobaseline.metrics import summarize
from geobaseline.runtime import seed_everything, seed_worker
from geobaseline.train import save_checkpoint
from .cache import load_cache_metadata
from .data import FusionDataset
from .model import GeoFusion
from . import VERSION

DEFAULT_CONFIG = {"seed": 406, "epochs": 30, "head_only_epochs": 2, "batch_size": 24,
                  "num_workers": 4, "width": 512, "height": 256, "crop_size": 160,
                  "lr_head": .0005, "lr_backbone": .00003, "weight_decay": .0001,
                  "patience": 5, "amp": True, "pretrained": True,
                  "use_signs": True, "use_road": True, "gradient_clip": 1.}


def move_batch(batch, device):
    *inputs, targets, indices = batch
    return [x.to(device, non_blocking=True) for x in inputs], targets.to(device, non_blocking=True), indices


def evaluate(model, loader, device, labels, support, amp=True):
    model.eval()
    k = len(labels)
    cm, correct3, correct5 = np.zeros((k, k), np.int64), np.zeros(k, np.int64), np.zeros(k, np.int64)
    nll, predictions = 0., []
    subsets = {name: {"samples": 0, "correct_top1": 0} for name in
               ("with_sign", "without_sign", "with_road_candidate", "without_road_candidate")}
    with torch.inference_mode():
        for batch in loader:
            inputs, targets, indices = move_batch(batch, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(*inputs)
            logits = logits.float()
            nll += F.cross_entropy(logits, targets, reduction="sum").item()
            top = logits.topk(min(5, k), dim=1).indices
            scores = logits.softmax(1).gather(1, top).cpu().tolist()
            t, p = targets.cpu().numpy(), top.cpu().numpy()
            np.add.at(cm, (t, p[:, 0]), 1)
            np.add.at(correct3, t, (p[:, :min(3, k)] == t[:, None]).any(1))
            np.add.at(correct5, t, (p == t[:, None]).any(1))
            has_sign = inputs[2].any(1).cpu().numpy()
            has_road = inputs[3][:, -2].cpu().numpy() > 0
            for name, mask in (("with_sign", has_sign), ("without_sign", ~has_sign),
                               ("with_road_candidate", has_road), ("without_road_candidate", ~has_road)):
                subsets[name]["samples"] += int(mask.sum())
                subsets[name]["correct_top1"] += int(((p[:, 0] == t) & mask).sum())
            for i, target, ids, probabilities in zip(indices.tolist(), t.tolist(), p.tolist(), scores):
                predictions.append({"index": i, "label_id": target, "top_ids": ids, "top_scores": probabilities})
    metrics, per_class = summarize(cm, correct3, correct5, nll, labels, support)
    if len(predictions) != len(loader.dataset) or len({p["index"] for p in predictions}) != len(predictions):
        raise RuntimeError("Missing or duplicate evaluation predictions")
    for value in subsets.values():
        value["top1_accuracy"] = value["correct_top1"] / value["samples"] if value["samples"] else None
    metrics["cue_subsets"] = subsets
    predictions.sort(key=lambda p: p["index"])
    return metrics, per_class, cm, predictions


def train_epoch(model, loader, optimizer, scaler, weights, device, config):
    model.train()
    total, n = 0., 0
    for step, batch in enumerate(loader):
        inputs, targets, _ = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=config["amp"] and device.type == "cuda"):
            logits = model(*inputs)
            loss = (F.cross_entropy(logits.float(), targets, reduction="none") * weights[targets]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(targets)
        n += len(targets)
        if step == 0 or (step+1) % 100 == 0:
            print(json.dumps({"batch": step+1, "batches": len(loader), "weighted_loss": loss.item()}), flush=True)
    return total / n


def run(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: run inside an allocated Slurm GPU job")
    labels, records, support, summary = load_prepared(args.prepared)
    cache = load_cache_metadata(args.features, summary)
    if not args.smoke and "implementation_sha256" not in cache["spec"]:
        raise ValueError("A full experiment requires a real detector/road cache with source provenance")
    implementation = {name: file_sha256(Path(__file__).with_name(name))
                      for name in ("train.py", "model.py", "data.py", "road.py")}
    config = DEFAULT_CONFIG.copy()
    if args.config:
        supplied = json.loads(Path(args.config).read_text())
        if set(supplied) - set(config):
            raise ValueError(f"Unknown config keys: {set(supplied)-set(config)}")
        config.update(supplied)
    if any(config[k] < 1 for k in ("epochs", "batch_size", "crop_size", "patience")):
        raise ValueError("Epochs, batch size, crop size and patience must be positive")
    seed_everything(config["seed"])
    output = Path(args.output)
    last = output / "last.pt"
    resume = torch.load(last, map_location="cpu", weights_only=True) if args.resume and last.exists() else None
    if resume:
        if resume["config"] != config or resume["labels"] != labels or resume["manifest_sha256"] != summary["manifest_sha256"]:
            raise ValueError("Resume requires the same config, label mapping and split")
        if resume["cache_fingerprint"] != cache["fingerprint"] or resume["fusion_version"] != VERSION:
            raise ValueError("Resume feature cache or implementation version changed")
        if resume.get("implementation_sha256") != implementation:
            raise ValueError("Fusion source changed since training; restore the original source to resume")
        if resume.get("smoke_run", False) != args.smoke:
            raise ValueError("A smoke run cannot resume as a full experiment")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty run without a valid last.pt; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    subsets = {s: [r for r in records if r["split"] == s] for s in ("train", "val", "test")}
    if args.smoke:
        subsets = {s: r[:max(2, config["batch_size"])] for s, r in subsets.items()}
    datasets = {s: FusionDataset(args.data_root, rows, args.features, config, s == "train")
                for s, rows in subsets.items()}
    generator = torch.Generator()
    loaders = {s: DataLoader(data, batch_size=config["batch_size"], shuffle=s == "train",
                            num_workers=config["num_workers"], pin_memory=device.type == "cuda",
                            worker_init_fn=seed_worker, generator=generator if s == "train" else None)
               for s, data in datasets.items()}
    model = GeoFusion(len(labels), pretrained=config["pretrained"] and resume is None,
                      use_signs=config["use_signs"], use_road=config["use_road"])
    # Normalization is fitted using TRAIN rows only, never validation/test cues.
    if resume:
        model.load_state_dict(resume["model"])
    else:
        train_dataset = datasets["train"]
        indices = [train_dataset.paths[r["relative_path"]] for r in subsets["train"]]
        road = train_dataset.road[indices]
        valid = road[:, -2] > 0
        if valid.any():
            model.road_mean.copy_(torch.from_numpy(road[valid].mean(0)))
            model.road_std.copy_(torch.from_numpy(road[valid].std(0).clip(.05)))
    model.to(device)
    encoders = [*model.scene.parameters(), *(model.crop.parameters() if model.crop is not None else [])]
    encoder_ids = {id(p) for p in encoders}
    head = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW([{"params": encoders, "lr": config["lr_backbone"]},
                                   {"params": head, "lr": config["lr_head"]}], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024., enabled=config["amp"] and device.type == "cuda")
    start, best, bad, history = 0, -1., 0, []
    if resume:
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        start, best, bad, history = resume["epoch"]+1, resume["best_score"], resume["bad_epochs"], resume["history"]
    weights = class_weights([int(r["train"]) for r in support]).to(device)
    save_json(output / "environment.json", {"python": platform.python_version(), "torch": str(torch.__version__),
              "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "manifest_sha256": summary["manifest_sha256"], "cache_fingerprint": cache["fingerprint"],
              "parameters": sum(p.numel() for p in model.parameters()), "smoke_run": args.smoke})
    save_json(output / "config.json", config)
    save_json(output / "labels.json", labels)
    for epoch in range(start, config["epochs"]):
        if bad >= config["patience"]:
            print(f"Early stopping after {bad} non-improving validation epochs", flush=True)
            break
        seed_everything(config["seed"] + epoch)
        generator.manual_seed(config["seed"] + epoch)
        model.set_phase(epoch < config["head_only_epochs"])
        began = time.monotonic()
        print(f"Fusion epoch {epoch+1}/{config['epochs']}", flush=True)
        loss = train_epoch(model, loaders["train"], optimizer, scaler, weights, device, config)
        metrics, _, _, _ = evaluate(model, loaders["val"], device, labels, support, config["amp"])
        score = metrics["macro_f1_supported"]
        improved = score > best
        best, bad = (score, 0) if improved else (best, bad+1)
        entry = {"epoch": epoch+1, "train_weighted_loss": loss, "val_macro_f1_supported": score,
                 "val_top1": metrics["top1_accuracy"], "val_top3": metrics["top3_accuracy"],
                 "val_top5": metrics["top5_accuracy"], "val_nll": metrics["unweighted_nll"],
                 "bad_epochs": bad, "lr_head": optimizer.param_groups[1]["lr"],
                 "seconds": time.monotonic()-began}
        scheduler.step()
        history.append(entry)
        state = {"fusion_version": VERSION, "implementation_sha256": implementation,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                 "config": config, "labels": labels, "manifest_sha256": summary["manifest_sha256"],
                 "cache_fingerprint": cache["fingerprint"], "best_score": best, "bad_epochs": bad,
                 "history": history, "smoke_run": args.smoke}
        save_checkpoint(last, state)
        if improved:
            save_checkpoint(output / "best.pt", state)
        save_json(output / "history.json", history)
        save_csv(output / "history.csv", history, list(entry))
        print(json.dumps(entry), flush=True)
    # Test is first used after checkpoint selection is finished.
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    metrics, per_class, confusion, predictions = evaluate(model, loaders["test"], device, labels, support, config["amp"])
    metrics.update({"checkpoint_epoch": checkpoint["epoch"]+1, "split": "test", "smoke_run": args.smoke,
                    "partial_evaluation": args.smoke,
                    "expected_split_samples": sum(r["split"] == "test" for r in records),
                    "manifest_sha256": summary["manifest_sha256"], "cache_fingerprint": cache["fingerprint"],
                    "best_checkpoint_sha256": file_sha256(output / "best.pt"),
                    "system": "EfficientNet-B0 + YOLO11n/MobileNetV3-small crops + OpenCV road cues + MLP"})
    export_report(output / "test", metrics, per_class, confusion, predictions, subsets["test"], labels)
    save_json(output / "complete.json", metrics)
    print(json.dumps({"stage": "complete", "metrics": metrics}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data-root", "prepared", "features", "output"):
        parser.add_argument("--"+field, required=True)
    parser.add_argument("--config")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true", help="Recover last.pt in output if present")
    parser.add_argument("--smoke", action="store_true", help="One batch per split; checkpoint marked smoke")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
