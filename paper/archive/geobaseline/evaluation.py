from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import EvaluationShardSampler, StreetDataset
from .io import load_prepared, save_csv, save_json
from .metrics import summarize
from .model import build_model
from .preprocessing import PREPROCESSING_VERSION
from .runtime import barrier, cleanup, seed_worker, setup


def evaluate(model, loader, device, labels, support, amp=True, collect_predictions=False, max_batches=None):
    """Call on every rank with the UNWRAPPED model: shards can have unequal lengths."""
    model.eval()
    if dist.is_initialized():
        # All ranks use rank-zero BN state. Do not invoke DDP.forward here:
        # its buffer collectives would deadlock when shard lengths differ.
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
    k = len(labels)
    cm = torch.zeros((k, k), dtype=torch.int64, device=device)
    correct3 = torch.zeros(k, dtype=torch.int64, device=device)
    correct5 = torch.zeros(k, dtype=torch.int64, device=device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    predictions = []
    use_amp = device.type == "cuda" and amp
    with torch.inference_mode():
        for batch_index, (images, targets, indices) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            logits = logits.float()
            loss_sum += F.cross_entropy(logits, targets, reduction="sum").double()
            top = logits.topk(min(5, k), dim=1).indices
            cm += torch.bincount(targets * k + top[:, 0], minlength=k * k).view(k, k)
            ok3 = (top[:, :min(3, k)] == targets[:, None]).any(dim=1)
            ok5 = (top == targets[:, None]).any(dim=1)
            correct3 += torch.bincount(targets[ok3], minlength=k)
            correct5 += torch.bincount(targets[ok5], minlength=k)
            if collect_predictions:
                probabilities = logits.softmax(dim=1).gather(1, top).cpu().tolist()
                for index, target, ids, scores in zip(indices.tolist(), targets.cpu().tolist(), top.cpu().tolist(), probabilities):
                    predictions.append({"index": index, "label_id": target, "top_ids": ids, "top_scores": scores})
    if dist.is_initialized():
        for tensor in (cm, correct3, correct5, loss_sum):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        if collect_predictions:
            parts = [None] * dist.get_world_size()
            dist.all_gather_object(parts, predictions)
            predictions = [row for part in parts for row in part]
    cm_np = cm.cpu().numpy()
    metrics, per_class = summarize(cm_np, correct3.cpu().numpy(), correct5.cpu().numpy(),
                                   loss_sum.item(), labels, support)
    expected = len(loader.dataset)
    metrics["expected_split_samples"] = expected
    metrics["partial_evaluation"] = max_batches is not None
    if max_batches is None and metrics["samples"] != expected:
        raise RuntimeError("Evaluation sample count differs from manifest (duplicate or missing shards).")
    if collect_predictions:
        predictions.sort(key=lambda row: row["index"])
        if len({r["index"] for r in predictions}) != metrics["samples"]:
            raise RuntimeError("Duplicate prediction indices across evaluation ranks.")
    return metrics, per_class, cm_np, predictions


def export_report(output, metrics, per_class, confusion, predictions, records, labels, plots=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "metrics.json", metrics)
    save_csv(output / "per_class.csv", per_class, list(per_class[0]))
    matrix_rows = [{"true_label": label, **{other: int(confusion[i, j]) for j, other in enumerate(labels)}}
                   for i, label in enumerate(labels)]
    save_csv(output / "confusion_matrix.csv", matrix_rows, ["true_label", *labels])
    pairs = [{"true_label": labels[i], "predicted_label": labels[j], "count": int(confusion[i, j])}
             for i in range(len(labels)) for j in range(len(labels)) if i != j and confusion[i, j] > 0]
    pairs.sort(key=lambda row: (-row["count"], row["true_label"], row["predicted_label"]))
    save_csv(output / "confused_pairs.csv", pairs, ["true_label", "predicted_label", "count"])
    prediction_rows = []
    for prediction in predictions:
        record = records[prediction["index"]]
        ids, scores = prediction["top_ids"], prediction["top_scores"]
        prediction_rows.append({"relative_path": record["relative_path"], "true_label": record["label"],
                                "predicted_label": labels[ids[0]], "top1_score": scores[0],
                                "top5_labels": json.dumps([labels[i] for i in ids], ensure_ascii=False),
                                "top5_scores": json.dumps(scores), "correct_top1": ids[0] == int(record["label_id"])})
    save_csv(output / "predictions.csv", prediction_rows,
             ["relative_path", "true_label", "predicted_label", "top1_score", "top5_labels", "top5_scores", "correct_top1"])
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        support = confusion.sum(axis=1, keepdims=True)
        normalized = np.divide(confusion, support, out=np.zeros_like(confusion, dtype=float), where=support > 0)
        fig, ax = plt.subplots(figsize=(18, 16))
        graph = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5)
        ax.set_yticks(range(len(labels)), labels, fontsize=5)
        ax.set(xlabel="Predicted label", ylabel="Ground truth", title="Confusion matrix (row normalized; empty rows have no test data)")
        fig.colorbar(graph, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(output / "confusion_matrix.png", dpi=140)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a fixed split; supports torchrun.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--max-batches", type=int, help="Smoke check only; report will be marked partial")
    args = parser.parse_args()
    device, rank, world = setup(args.device)
    try:
        labels, all_records, support, summary = load_prepared(args.prepared)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["labels"] != labels or checkpoint["manifest_sha256"] != summary["manifest_sha256"]:
            raise ValueError("Checkpoint label mapping/split fingerprint does not match prepared dataset.")
        if checkpoint["preprocessing_version"] != PREPROCESSING_VERSION:
            raise ValueError("Preprocessing changed since training; use matching code/config.")
        config = checkpoint["config"]
        records = [r for r in all_records if r["split"] == args.split]
        dataset = StreetDataset(args.data_root, records, config)
        workers = args.num_workers if args.num_workers is not None else config["num_workers"]
        loader = DataLoader(dataset, batch_size=args.batch_size or config["batch_size"],
                            sampler=EvaluationShardSampler(dataset, rank, world), num_workers=workers,
                            pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
        model = build_model(len(labels), pretrained=False, architecture=config["architecture"]).to(device)
        model.load_state_dict(checkpoint["model"])
        output = Path(args.output)
        if rank == 0:
            if output.exists() and any(output.iterdir()):
                raise ValueError("Evaluation output is not empty. Use a new output directory.")
            output.mkdir(parents=True, exist_ok=True)
        barrier()
        started = time.perf_counter()
        metrics, per_class, confusion, predictions = evaluate(model, loader, device, labels, support,
                                                               config["amp"], True, args.max_batches)
        elapsed = time.perf_counter() - started
        if rank == 0:
            metrics.update({"split": args.split, "checkpoint_epoch": checkpoint["epoch"] + 1,
                            "manifest_sha256": summary["manifest_sha256"], "world_size": world,
                            "device": str(device), "smoke_checkpoint": checkpoint.get("smoke_run", False),
                            "evaluation_seconds_including_io": elapsed,
                            "images_per_second_including_io": metrics["samples"] / elapsed})
            export_report(output, metrics, per_class, confusion, predictions, records, labels, not args.no_plots)
            print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
        barrier()
    finally:
        cleanup()


if __name__ == "__main__":
    main()

