from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import functional as TF

from .preprocessing import MEAN, STD, prepare_image


class StreetDataset(Dataset):
    def __init__(self, root, records, config, training=False):
        self.root, self.records, self.config = Path(root), records, config
        self.jitter = transforms.ColorJitter(brightness=config["brightness"], contrast=config["contrast"]) if training else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        path = self.root / row["relative_path"]
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                if self.jitter:
                    image = self.jitter(image)
                image = prepare_image(image, self.config["width"], self.config["height"], self.config["mask_ui"])
            tensor = TF.normalize(TF.to_tensor(image), MEAN, STD)
        except Exception as exc:
            # Never silently skip an image: it changes coverage and can hang DDP.
            raise RuntimeError(f"Cannot load {path}. Re-run preparation if data changed.") from exc
        return tensor, int(row["label_id"]), index


class EvaluationShardSampler(Sampler):
    """No padding or duplicate evaluation samples, even when len % world != 0."""
    def __init__(self, dataset, rank=0, world_size=1):
        self.length, self.rank, self.world_size = len(dataset), rank, world_size

    def __iter__(self):
        return iter(range(self.rank, self.length, self.world_size))

    def __len__(self):
        return len(range(self.rank, self.length, self.world_size))


def class_weights(train_counts, method="sqrt_inverse", max_ratio=10.0):
    counts = torch.as_tensor(train_counts, dtype=torch.float32)
    if torch.any(counts <= 0):
        raise ValueError("Every output class must have at least one training sample.")
    if method == "none":
        return torch.ones_like(counts)
    if method != "sqrt_inverse" or max_ratio < 1:
        raise ValueError("Use class_balance='none' or 'sqrt_inverse', max_weight_ratio >= 1.")
    weights = (counts.max() / counts).sqrt().clamp(max=max_ratio)
    # Expected per-example weight on the natural train distribution is one.
    # This bounds the rare/common weight ratio without oversampling singletons.
    return weights / ((weights * counts).sum() / counts.sum())

