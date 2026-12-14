"""Verify, predict or evaluate with a matched full-data and dense checkpoint pair."""

import argparse
import json
from pathlib import Path
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from geobaseline.evaluation import export_report
from geobaseline.io import file_sha256, load_json
from geobaseline.runtime import seed_everything
from .foundation_cache import RawImages, collate_images
from .full_model import SEEDS, SPLIT, native_model, predict_batch, read_pair
from .streetclip_rerank import rank_report
from .train import MANIFEST, verify_split


def evaluate_test(pair, model, processor, device, images, prepared, output, workers):
    labels, rows, support, _ = verify_split(prepared)
    if labels != pair.labels:
        raise ValueError("Checkpoint labels differ from the evaluation split")
    records = [r for r in rows if r["split"] == "test"]
    if len(records) != 7504:
        raise ValueError("Only the complete test split can be evaluated")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty evaluation directory: {output}")
    data = RawImages(images, records)
    loader = DataLoader(
        data, batch_size=4, shuffle=False, num_workers=workers, collate_fn=collate_images
    )
    predictions = []
    all_ids = []
    for batch, indices in loader:
        if indices != list(range(len(predictions), len(predictions) + len(batch))):
            raise ValueError("Test image order changed")
        ids, values = predict_batch(pair, model, processor, batch, device)
        all_ids.append(ids.cpu())
        for index, top, scores in zip(indices, ids.tolist(), values.softmax(1).tolist()):
            predictions.append({"index": index, "top_ids": top, "top_scores": scores})
    targets = torch.tensor([int(r["label_id"]) for r in records])
    metrics, per_class, cm = rank_report(torch.cat(all_ids), targets, labels, support)
    metrics.update(
        seed=pair.seed,
        manifest_sha256=MANIFEST,
        split="test",
        variant="B1_top10",
        candidate_count=10,
        returned_predictions=5,
        local_weight=pair.local_weight,
        dense_weight=pair.dense_weight,
        test_used_for_selection=False,
        prediction_score_type="Softmax on the five returned logits after global Top-10 reranking",
    )
    export_report(output, metrics, per_class, cm, predictions, records, labels, plots=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "predict", "evaluate"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--run", type=Path, help="Directory with base.pt and uniform.pt")
    parser.add_argument(
        "--reference", action="store_true", help="Require exact historical checkpoint hashes"
    )
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path, help="Empty directory for test reports")
    parser.add_argument("--prepared", type=Path, default=SPLIT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if (args.action == "predict") != (args.image is not None):
        parser.error("Provide --image only for predict")
    if args.workers < 0 or (args.output and args.action != "evaluate"):
        parser.error("Use nonnegative workers and provide --output only for evaluate")
    run = args.run or args.root / "runs/full_train" / f"seed_{args.seed}"
    if (run / "training_complete.json").exists():
        checksums = load_json(run / "training_complete.json")["sha256"]
        for name in ("base.pt", "uniform.pt", "validation.json"):
            if file_sha256(run / name) != checksums[name]:
                raise ValueError("Training output changed: " + name)
    device = torch.device("cpu" if args.action == "verify" else args.device)
    seed_everything(args.seed, True)
    pair = read_pair(
        run / "base.pt", run / "uniform.pt", device, seed=args.seed, reference=args.reference
    )
    result = {
        "seed": pair.seed,
        "lambda": pair.local_weight,
        "beta": pair.dense_weight,
        "reference_hashes_checked": args.reference,
    }
    if args.action != "verify":
        model, processor = pair.encoder(native_model(args.root), device)
        if args.action == "predict":
            with Image.open(args.image) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            ids, values = predict_batch(pair, model, processor, [image], device)
            result["top5"] = [
                {"label": pair.labels[i], "score": score}
                for i, score in zip(ids[0].tolist(), values[0].tolist())
            ]
        else:
            result = evaluate_test(
                pair,
                model,
                processor,
                device,
                args.root / "data/compressed_dataset",
                args.prepared,
                args.output or run / "test",
                args.workers,
            )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
