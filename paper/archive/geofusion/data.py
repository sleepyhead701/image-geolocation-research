from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from geobaseline.preprocessing import MEAN, STD, FILL, mask_interface, prepare_image
from .road import ROAD_DIM


class FusionDataset(Dataset):
    def __init__(self, root, records, features, config, training=False):
        self.root, self.records, self.config = Path(root), records, config
        with np.load(features, allow_pickle=False) as data:
            self.boxes, self.scores, self.road = data["boxes"], data["scores"], data["road"]
            self.paths = {p: i for i, p in enumerate(data["paths"].tolist())}
        if self.road.shape[1] != ROAD_DIM or len(self.paths) != len(self.road):
            raise ValueError("Invalid feature cache shape or duplicate paths")
        if any(r["relative_path"] not in self.paths for r in records):
            raise ValueError("Feature cache does not cover the requested split")
        self.jitter = transforms.ColorJitter(brightness=.1, contrast=.1) if training else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        feature_index = self.paths[row["relative_path"]]
        with Image.open(self.root / row["relative_path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        # Geometric transforms/flips would invalidate cached boxes and road direction.
        # Crop/global appearance jitter is mild; handcrafted cues remain deterministic.
        augmented = self.jitter(image) if self.jitter else image
        masked = mask_interface(augmented)
        scene = prepare_image(augmented, self.config["width"], self.config["height"], True)
        scene = TF.normalize(TF.to_tensor(scene), MEAN, STD)
        size = self.config["crop_size"]
        crops, valid = [], []
        for box, score in zip(self.boxes[feature_index], self.scores[feature_index]):
            if score <= 0:
                crop, has_crop = Image.new("RGB", (size, size), FILL), False
            else:
                x0, y0, x1, y1 = box
                dx, dy = .08*(x1-x0), .08*(y1-y0)
                box_px = (max(0, int((x0-dx)*image.width)), max(0, int((y0-dy)*image.height)),
                          min(image.width, int(np.ceil((x1+dx)*image.width))),
                          min(image.height, int(np.ceil((y1+dy)*image.height))))
                crop = masked.crop(box_px)
                crop = prepare_image(crop, size, size, False)
                has_crop = True
            crops.append(TF.normalize(TF.to_tensor(crop), MEAN, STD))
            valid.append(has_crop)
        return (scene, torch.stack(crops), torch.tensor(valid),
                torch.from_numpy(self.road[feature_index].copy()),
                torch.from_numpy(self.scores[feature_index].copy()),
                int(row["label_id"]), index)
