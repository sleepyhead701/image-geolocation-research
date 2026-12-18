"""Convert GTSDB into one-class signs and train YOLO11n; no country test labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from PIL import Image

from geobaseline.io import file_sha256, save_json


def prepare(source, output):
    source, output = Path(source), Path(output)
    gt_files = sorted(source.rglob("gt.txt"))
    if len(gt_files) != 1:
        raise ValueError(f"Expected one GTSDB gt.txt, found {gt_files}")
    annotations = {}
    for line in gt_files[0].read_text().splitlines():
        name, x0, y0, x1, y1, category = line.strip().split(";")
        annotations.setdefault(name, []).append(tuple(map(int, (x0, y0, x1, y1))))
    images = sorted(source.rglob("*.ppm"))
    ids = {int(p.stem) for p in images}
    if ids != set(range(600)):
        raise ValueError("Expected the 600 full-resolution GTSDB TRAIN images")
    shuffled = list(range(600))
    random.Random(406).shuffle(shuffled)
    val_ids = set(shuffled[:120])
    split_ids = {s: [] for s in ("train", "val")}
    for path in images:
        i = int(path.stem)
        split = "val" if i in val_ids else "train"
        split_ids[split].append(i)
        image_dir, label_dir = output / "images" / split, output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            w, h = image.size
            image.convert("RGB").save(image_dir / (path.stem + ".jpg"), quality=95)
        lines = []
        for x0, y0, x1, y1 in annotations.get(path.name, []):
            # Original GTSDB endpoints are inclusive.
            x1, y1 = min(x1+1, w), min(y1+1, h)
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(f"Invalid box in {path.name}")
            lines.append(f"0 {(x0+x1)/(2*w):.8f} {(y0+y1)/(2*h):.8f} {(x1-x0)/w:.8f} {(y1-y0)/h:.8f}")
        (label_dir / (path.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    (output / "data.yaml").write_text(f"path: {json.dumps(str(output.resolve()))}\ntrain: images/train\nval: images/val\nnames:\n  0: traffic_sign\n")
    save_json(output / "provenance.json", {"dataset": "GTSDB", "gt_sha256": file_sha256(gt_files[0]),
              "source": "https://github.com/houbensebastian/GermanTrafficSignBenchmarks",
              "split_ids": split_ids, "seed": 406, "target": "all annotated sign types collapsed to traffic_sign",
              "limitation": "German signs only; generalization to other countries is unverified."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    from ultralytics import YOLO
    output = Path(args.output)
    done = output / "complete.json"
    if done.exists():
        state = json.loads(done.read_text())
        if file_sha256(output / "weights/best.pt") != state["best_sha256"]:
            raise ValueError("Completed detector weights changed")
        print("Detector already complete", flush=True)
        return
    if not (Path(args.prepared) / "provenance.json").exists():
        prepare(args.source, args.prepared)
    last = output / "weights/last.pt"
    # Ultralytics checkpoints are produced locally by this job, not untrusted inputs.
    if last.exists():
        import torch
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved.get("optimizer") is not None:
            model = YOLO(str(last))
            model.train(resume=True, device=args.device, workers=4)
        elif not (output / "weights/best.pt").exists():
            raise ValueError("Finished detector checkpoint has no corresponding best.pt")
    else:
        model = YOLO(args.weights)
        model.train(data=str(Path(args.prepared) / "data.yaml"), epochs=args.epochs,
                    imgsz=960, batch=args.batch_size, device=args.device, workers=4,
                    optimizer="AdamW", lr0=.001, lrf=.05, cos_lr=True, patience=15,
                    seed=406, deterministic=False, fliplr=0., flipud=0., hsv_h=0.,
                    mosaic=.5, close_mosaic=10, mixup=0., project=str(output.parent.resolve()),
                    name=output.name, exist_ok=True, save=True, plots=True)
    model = YOLO(str(output / "weights/best.pt"))
    metrics = model.val(data=str(Path(args.prepared) / "data.yaml"), split="val", device=args.device,
                        imgsz=960, batch=args.batch_size, workers=4,
                        project=str(output.parent.resolve()), name=output.name+"_validation", plots=True)
    save_json(done, {"best_sha256": file_sha256(output / "weights/best.pt"),
                     "initial_weights_sha256": file_sha256(args.weights),
                     "dataset_provenance": json.loads((Path(args.prepared) / "provenance.json").read_text()),
                     "validation_metrics": {k: float(v) for k, v in metrics.results_dict.items()},
                     "limitation": "Model-selected validation on 120 German images; not an independent detection test or worldwide validation."})


if __name__ == "__main__":
    main()
