"""Frozen global tensors plus optional real crops; no blank-crop CNN passes."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from geobaseline.preprocessing import mask_interface, prepare_image, MEAN, STD


def prepare_sign_inputs(image, boxes, scores, size=160, jitter=None):
    valid = np.asarray(scores)>0
    crops = torch.zeros(len(scores),3,size,size)
    quality = np.zeros((len(scores),4),np.float32)
    if valid.any():
        augmented = jitter(image) if jitter else image
        masked = mask_interface(augmented)
        for i in np.flatnonzero(valid):
            x0,y0,x1,y1 = boxes[i]
            dx,dy = .08*(x1-x0),.08*(y1-y0)
            coords = (max(0,int((x0-dx)*image.width)),max(0,int((y0-dy)*image.height)),
                      min(image.width,int(np.ceil((x1+dx)*image.width))),
                      min(image.height,int(np.ceil((y1+dy)*image.height))))
            original = image.crop(coords)
            gray = cv2.cvtColor(np.asarray(original),cv2.COLOR_RGB2GRAY)
            sharp = float(cv2.Laplacian(gray,cv2.CV_32F).var())
            quality[i] = [scores[i],min(1.,min((x1-x0)*image.width,(y1-y0)*image.height)/64.),
                          min(1.,math.sqrt(float((x1-x0)*(y1-y0)))/.1),
                          min(1.,math.log1p(sharp)/math.log1p(1000.))]
            crop = prepare_image(masked.crop(coords),size,size,False)
            crops[i] = TF.normalize(TF.to_tensor(crop),MEAN,STD)
    return crops,torch.from_numpy(valid.copy()),torch.from_numpy(quality)


class ResidualDataset(Dataset):
    def __init__(self, root, rows, features, global_cache, use_signs, training=False, crop_size=160):
        self.root, self.records, self.use_signs = Path(root), rows, use_signs
        self.crop_size = crop_size
        self.jitter = transforms.ColorJitter(brightness=.1, contrast=.1) if training else None
        self.global_cache = Path(global_cache)
        self.globals = np.load(self.global_cache/'scene_features.npy', mmap_mode='r')
        self.base_logits = np.load(self.global_cache/'baseline_logits.npy', mmap_mode='r')
        self.global_paths = {p:i for i,p in enumerate(json.loads((self.global_cache/'paths.json').read_text()))}
        with np.load(features, allow_pickle=False) as d:
            self.boxes, self.scores, self.road = d['boxes'], d['scores'], d['road']
            self.feature_paths = {p:i for i,p in enumerate(d['paths'].tolist())}
        if len(self.global_paths) != len(self.globals) or len(self.feature_paths) != len(self.road):
            raise ValueError('Duplicate cached paths')
        if any(r['relative_path'] not in self.global_paths or r['relative_path'] not in self.feature_paths for r in rows):
            raise ValueError('A requested split is missing from the cache')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        global_id, feature_id = self.global_paths[row['relative_path']], self.feature_paths[row['relative_path']]
        scores = self.scores[feature_id].copy()
        valid = scores > 0
        count, size = len(scores), self.crop_size
        crops = torch.zeros(count, 3, size, size)
        quality = np.zeros((count,4), np.float32)
        if self.use_signs and valid.any():
            with Image.open(self.root/row['relative_path']) as raw:
                image = ImageOps.exif_transpose(raw).convert('RGB')
            crops,_,q = prepare_sign_inputs(image,self.boxes[feature_id],scores,size,self.jitter)
            quality = q.numpy()
        return {'scene_features':torch.from_numpy(self.globals[global_id].copy()),
                'base_logits':torch.from_numpy(self.base_logits[global_id].copy()),
                'crops':crops,'crop_mask':torch.from_numpy(valid.copy()),
                'road':torch.from_numpy(self.road[feature_id].copy()),
                'scores':torch.from_numpy(scores),'quality':torch.from_numpy(quality),
                'target':int(row['label_id']),'index':index}


def move_batch(batch, device):
    moved = {k:v.to(device,non_blocking=True) for k,v in batch.items() if k != 'index'}
    targets = moved.pop('target')
    return moved, targets, batch['index']
