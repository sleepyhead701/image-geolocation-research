"""Resumable, label-free YOLO detections and OpenCV feature extraction."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
from PIL import Image, ImageOps

from geobaseline.io import file_sha256, load_prepared, save_json
from geobaseline.preprocessing import mask_interface, PREPROCESSING_VERSION
from .road import extract_road, valid_scene_mask, ROAD_NAMES, ROAD_VERSION


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_cache_metadata(features, summary):
    meta = json.loads(Path(features).with_suffix(".json").read_text(encoding="utf-8"))
    if meta["spec"]["manifest_sha256"] != summary["manifest_sha256"]:
        raise ValueError("Feature cache belongs to a different manifest")
    if meta["spec"]["preprocessing_version"] != PREPROCESSING_VERSION or meta["spec"]["road_version"] != ROAD_VERSION:
        raise ValueError("Feature preprocessing version changed")
    if meta["npz_sha256"] != file_sha256(features):
        raise ValueError("Feature cache was modified after export")
    source_root = Path(__file__).resolve().parents[1]
    for name, expected in meta["spec"].get("implementation_sha256", {}).items():
        if file_sha256(source_root / name) != expected:
            raise ValueError(f"Feature-extraction source changed: {name}")
    return meta


def select_boxes(result, image, max_crops):
    boxes, scores = [], []
    valid = valid_scene_mask(image.size) > 0
    w, h = image.size
    if result.boxes is None:
        return boxes, scores
    candidates = sorted(zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()),
                        key=lambda p: (-p[1], p[0]))
    for box, score in candidates:
        x0, y0, x1, y1 = box
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
        if x1-x0 < 6 or y1-y0 < 6 or valid[y0:y1, x0:x1].mean() < .8:
            continue
        boxes.append([x0/w, y0/h, x1/w, y1/h])
        scores.append(float(score))
        if len(boxes) == max_crops:
            break
    return boxes, scores


def run(args):
    from ultralytics import YOLO, __version__ as ultra_version
    import torch
    labels, rows, support, summary = load_prepared(args.prepared)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    weights = Path(args.detector).resolve()
    model = YOLO(str(weights))
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    # COCO's stop_sign alone is not a general traffic-sign detector.
    if names != ["traffic_sign"]:
        raise ValueError(f"Expected a trained one-class traffic_sign detector, got {names}")
    spec = {"manifest_sha256": summary["manifest_sha256"], "detector_sha256": file_sha256(weights),
            "detector_names": names, "ultralytics_version": ultra_version,
            "confidence": args.confidence, "iou": .5, "imgsz": args.imgsz,
            "max_crops": args.max_crops, "preprocessing_version": PREPROCESSING_VERSION,
            "road_version": ROAD_VERSION, "road_names": ROAD_NAMES,
            "implementation_sha256": {name: file_sha256(Path(__file__).resolve().parents[1] / name)
                                       for name in ("geofusion/cache.py", "geofusion/road.py",
                                                    "geobaseline/preprocessing.py")}}
    fingerprint = canonical_hash(spec)
    connection = sqlite3.connect(output / "progress.sqlite")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS features (idx INTEGER PRIMARY KEY, sha256 TEXT NOT NULL, payload TEXT NOT NULL)")
    prior = connection.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()
    if prior and prior[0] != fingerprint:
        raise ValueError("Cache settings/model/source changed. Use a new cache directory.")
    with connection:
        connection.execute("INSERT OR IGNORE INTO metadata VALUES ('fingerprint', ?)", (fingerprint,))
    completed = {i: sha for i, sha in connection.execute("SELECT idx, sha256 FROM features")}
    for i, sha in completed.items():
        if i >= len(rows) or rows[i]["sha256"] != sha:
            raise ValueError("Invalid recovered feature row")
    pending = [i for i in range(len(rows)) if i not in completed]
    started = time.monotonic()
    print(json.dumps({"stage": "feature_cache", "recovered": len(completed), "pending": len(pending)}), flush=True)
    for offset in range(0, len(pending), args.batch_size):
        indices = pending[offset:offset+args.batch_size]
        images = []
        for i in indices:
            data = (Path(args.data_root) / rows[i]["relative_path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != rows[i]["sha256"]:
                raise ValueError(f"Image bytes differ from frozen split: {rows[i]['relative_path']}")
            with Image.open(io.BytesIO(data)) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        results = model.predict([mask_interface(im) for im in images], device=args.device,
                                imgsz=args.imgsz, conf=args.confidence, iou=.5,
                                max_det=50, half=False, rect=False, verbose=False, save=False)
        with connection:
            for i, image, result in zip(indices, images, results):
                boxes, scores = select_boxes(result, image, args.max_crops)
                payload = {"boxes": boxes, "scores": scores, "road": extract_road(image).tolist()}
                connection.execute("INSERT INTO features VALUES (?, ?, ?)",
                                   (i, rows[i]["sha256"], json.dumps(payload, allow_nan=False)))
        if offset == 0 or (offset//args.batch_size+1) % 100 == 0 or offset+len(indices) == len(pending):
            print(json.dumps({"done": len(completed)+offset+len(indices), "total": len(rows),
                              "new_seconds": round(time.monotonic()-started, 1)}), flush=True)
    boxes = np.zeros((len(rows), args.max_crops, 4), np.float32)
    scores = np.zeros((len(rows), args.max_crops), np.float32)
    road = np.zeros((len(rows), len(ROAD_NAMES)), np.float32)
    for i, _, payload in connection.execute("SELECT idx, sha256, payload FROM features ORDER BY idx"):
        entry = json.loads(payload)
        n = len(entry["scores"])
        boxes[i, :n], scores[i, :n], road[i] = np.asarray(entry["boxes"]).reshape(n, 4), entry["scores"], entry["road"]
    npz = output / "features.npz"
    with (output / "features.npz.tmp").open("wb") as handle:
        np.savez_compressed(handle, boxes=boxes, scores=scores, road=road,
                            paths=np.asarray([r["relative_path"] for r in rows]))
    (output / "features.npz.tmp").replace(npz)
    coverage = {}
    for split in ("train", "val", "test"):
        selected = np.array([r["split"] == split for r in rows])
        coverage[split] = {"images": int(selected.sum()),
                           "with_sign": int((scores[selected].max(1) > 0).sum()),
                           "with_road_candidate": int((road[selected, -2] > 0).sum())}
    save_json(output / "features.json", {"spec": spec, "fingerprint": fingerprint,
                                         "npz_sha256": file_sha256(npz), "images": len(rows), "coverage": coverage})
    connection.close()
    print(json.dumps({"stage": "feature_cache_complete", "coverage": coverage}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--detector", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--max-crops", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.max_crops < 1 or args.batch_size < 1 or not 0 < args.confidence < 1:
        parser.error("Invalid crop count, batch size or confidence")
    run(args)


if __name__ == "__main__":
    main()
