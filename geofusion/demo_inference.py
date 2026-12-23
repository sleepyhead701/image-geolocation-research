"""Reusable single-image inference for the CLI and local presentation demo."""
from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

from geobaseline.io import load_json
from .foundation_backbones import download_model, load_encoder
from .foundation_train import CountryHead
from .streetclip_adapt import attach_lora, restore_adapters, encode_train
from .streetclip_views import encode_e2_tiles
from .streetclip_rerank import local_scores, rerank


class DemoPredictor:
    """Keep the encoder and heads in memory between presentation cases."""

    def __init__(self, checkpoint: Path, models_root: Path, device: str = "auto"):
        self.checkpoint = Path(checkpoint)
        chosen = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = torch.device(chosen)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if len(state["labels"]) != 124 or state["size"] != [672, 294] or state["crop_size"] != 336:
            raise ValueError("Expected a portable LoRA672 candidate-rerank checkpoint")
        native = download_model("streetclip", Path(models_root))
        if native is None or state["native_weights"] != load_json(native / "verified_weights.json"):
            raise ValueError("The official backbone differs from training initialization")

        self.encoder, self.processor = load_encoder("streetclip", native, self.device)
        attach_lora(self.encoder, state["lora"])
        restore_adapters(self.encoder, state["adapters"])
        self.encoder.eval().requires_grad_(False)
        self.head = CountryHead(768, 124).to(self.device)
        self.head.load_state_dict(state["head"])
        self.head.eval()
        self.local = CountryHead(768, 124).to(self.device)
        self.local.load_state_dict(state["local_head"])
        self.local.eval()
        self.labels = state["labels"]
        self.seed = state["seed"]
        self.weight = state["lambda"]

    def predict(self, image_path: Path) -> dict:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        return self.predict_image(image, mask_ui=True, image_name=str(image_path))

    def predict_image(self, image: Image.Image, *, mask_ui: bool = False, image_name: str = "uploaded image") -> dict:
        started = time.perf_counter()
        with torch.inference_mode():
            global_logits = self.head(encode_train(
                [image], self.encoder, self.processor, self.device, (672, 294), mask_ui=mask_ui))
            crops = encode_e2_tiles([image], self.encoder, self.processor, self.device, mask_ui=mask_ui)
            global_scores, global_ids = global_logits.topk(5, dim=1)
            ids, scores = rerank(
                global_logits, local_scores(self.local, crops, "classwise"), self.weight)

        def rows(indices, values):
            return [{"country": self.labels[i], "score": float(score)}
                    for i, score in zip(indices[0].tolist(), values[0].tolist())]

        return {
            "seed": self.seed,
            "lambda": self.weight,
            "image": image_name,
            "global_predictions": rows(global_ids, global_scores),
            "predictions": rows(ids, scores),
            "score_definition": "Uncalibrated global logit plus lambda times local log-mean-exp; not a probability",
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
