from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import StreetDataset
from .model import build_model
from .preprocessing import PREPROCESSING_VERSION


def main():
    parser = argparse.ArgumentParser(description="Predict top-k labels using the checkpoint's exact preprocessing.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["preprocessing_version"] != PREPROCESSING_VERSION:
        raise ValueError("Checkpoint preprocessing version does not match this code.")
    labels, config = checkpoint["labels"], checkpoint["config"]
    path = Path(args.image).resolve()
    dataset = StreetDataset(path.parent, [{"relative_path": path.name, "label_id": 0}], config)
    tensor, _, _ = dataset[0]
    model = build_model(len(labels), False, config["architecture"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    with torch.inference_mode():
        scores, indices = model(tensor.unsqueeze(0).to(device)).float().softmax(dim=1).topk(min(args.top_k, len(labels)))
    print(json.dumps({"image": str(path), "num_labels": len(labels),
                      "smoke_checkpoint": checkpoint.get("smoke_run", False),
                      "predictions": [{"label": labels[i], "score": score} for i, score in zip(indices[0].tolist(), scores[0].tolist())],
                      "note": "Softmax scores are uncalibrated. Labels outside the candidate set are not detected as unknown."},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

