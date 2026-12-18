"""Full-system inference and visual evidence for one image."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torchvision.transforms import functional as TF

from geobaseline.io import file_sha256, save_json
from geobaseline.preprocessing import mask_interface, prepare_image, MEAN, STD, FILL
from .cache import select_boxes
from .road import extract_road, ROAD_NAMES
from .model import GeoFusion
from . import VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "checkpoint", "detector", "output"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from ultralytics import YOLO
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["fusion_version"] != VERSION:
        raise ValueError("Fusion checkpoint version mismatch")
    config, labels = checkpoint["config"], checkpoint["labels"]
    # Cache provenance is bundled with a finished training run by the HPC script.
    provenance_path = Path(args.checkpoint).parent / "features_provenance.json"
    if not provenance_path.exists():
        raise ValueError("Copy features.json to features_provenance.json beside the checkpoint")
    import json
    provenance = json.loads(provenance_path.read_text())
    spec = provenance["spec"]
    if provenance["fingerprint"] != checkpoint["cache_fingerprint"] or file_sha256(args.detector) != spec["detector_sha256"]:
        raise ValueError("Detector/cache provenance differs from training")
    device = torch.device(args.device)
    model = GeoFusion(len(labels), False, config["use_signs"], config["use_road"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with Image.open(args.image) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    detector = YOLO(args.detector)
    result = detector.predict(mask_interface(image), device=str(device), imgsz=spec["imgsz"],
                              conf=spec["confidence"], iou=spec["iou"], max_det=50,
                              rect=False, verbose=False, save=False)[0]
    boxes, confidence = select_boxes(result, image, spec["max_crops"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    size, masked = config["crop_size"], mask_interface(image)
    crops = []
    overlay = masked.copy()
    draw = ImageDraw.Draw(overlay)
    for i, box in enumerate(boxes):
        x0, y0, x1, y1 = box
        dx, dy = .08*(x1-x0), .08*(y1-y0)
        coords = (max(0, int((x0-dx)*image.width)), max(0, int((y0-dy)*image.height)),
                  min(image.width, int(np.ceil((x1+dx)*image.width))),
                  min(image.height, int(np.ceil((y1+dy)*image.height))))
        crop = prepare_image(masked.crop(coords), size, size, False)
        crop.save(output / f"sign_{i}.jpg")
        crops.append(crop)
        draw.rectangle(coords, outline="red", width=3)
        draw.text((coords[0], max(0, coords[1]-12)), f"sign {confidence[i]:.2f}", fill="red")
    count = len(crops)
    crops += [Image.new("RGB", (size, size), FILL)] * (spec["max_crops"]-count)
    scene = prepare_image(image, config["width"], config["height"], True)
    road, detail = extract_road(image, diagnostics=True)
    tensors = [TF.normalize(TF.to_tensor(scene), MEAN, STD)[None],
               torch.stack([TF.normalize(TF.to_tensor(c), MEAN, STD) for c in crops])[None],
               torch.tensor([[i < count for i in range(spec["max_crops"])]]),
               torch.from_numpy(road)[None],
               torch.tensor([confidence+[0.]*(spec["max_crops"]-count)])]
    with torch.inference_mode():
        probabilities = model(*[t.to(device) for t in tensors]).float().softmax(1)[0]
    values, ids = probabilities.topk(min(5, len(labels)))
    prediction = {"top5": [{"label": labels[i], "score": float(v)} for i, v in zip(ids.tolist(), values.tolist())],
                  "sign_boxes_xyxy_normalized": boxes, "sign_confidence": confidence,
                  "road_cues": dict(zip(ROAD_NAMES, road.tolist())),
                  "note": "Softmax scores are not calibrated confidence; road masks are heuristic candidates."}
    save_json(output / "prediction.json", prediction)
    overlay.save(output / "signs_overlay.jpg")
    scene.save(output / "scene_input.jpg")
    for name in ("roi", "white", "yellow", "edges"):
        Image.fromarray(detail[name]).save(output / f"road_{name}.png")
    road_overlay = detail["rgb"].copy()
    for x0, y0, x1, y1 in detail["segments"]:
        cv2.line(road_overlay, (x0, y0), (x1, y1), (255, 0, 0), 2)
    Image.fromarray(road_overlay).save(output / "road_lines.jpg")
    print(json.dumps(prediction, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
