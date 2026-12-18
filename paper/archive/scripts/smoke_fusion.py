"""Local integration check using real images and explicitly synthetic boxes.

This verifies training/checkpoint/evaluation plumbing; it is NOT a detector or
country-accuracy experiment. All outputs and checkpoints are marked smoke.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps

from geobaseline.io import load_prepared, save_json, file_sha256
from geobaseline.preprocessing import PREPROCESSING_VERSION
from geofusion.cache import canonical_hash
from geofusion.road import extract_road, ROAD_DIM, ROAD_VERSION


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="artifacts/smoke_fusion")
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    _, rows, _, summary = load_prepared("artifacts/baseline124")
    chosen = []
    for split in ("train", "val", "test"):
        chosen.extend([r for r in rows if r["split"] == split][:2])
    paths = [r["relative_path"] for r in chosen]
    boxes = np.zeros((len(chosen), 4, 4), np.float32)
    scores = np.zeros((len(chosen), 4), np.float32)
    # Alternating missing/present crops exercise both paths, including gradients.
    boxes[::2, 0] = [.2, .2, .3, .4]
    scores[::2, 0] = .8
    road = []
    for row in chosen:
        with Image.open(Path("compressed_dataset") / row["relative_path"]) as im:
            road.append(extract_road(ImageOps.exif_transpose(im).convert("RGB")))
    npz = output / "features.npz"
    np.savez_compressed(npz, boxes=boxes, scores=scores, road=np.asarray(road), paths=np.asarray(paths))
    spec = {"manifest_sha256": summary["manifest_sha256"], "preprocessing_version": PREPROCESSING_VERSION,
            "road_version": ROAD_VERSION, "purpose": "SMOKE ONLY - SYNTHETIC BOXES"}
    save_json(output / "features.json", {"spec": spec, "fingerprint": canonical_hash(spec), "npz_sha256": file_sha256(npz)})
    config = {"epochs": 1, "batch_size": 2, "num_workers": 0, "width": 128, "height": 64,
              "crop_size": 64, "pretrained": False, "head_only_epochs": 0}
    save_json(output / "config.json", config)
    cmd = [sys.executable, "-m", "geofusion.train", "--data-root", "compressed_dataset", "--prepared", "artifacts/baseline124",
           "--features", str(npz), "--config", str(output / "config.json"), "--output", str(output / "run"),
           "--device", args.device, "--smoke", "--resume"]
    subprocess.run(cmd, check=True)
    # Resume must reload last.pt without adding epochs or resetting early stopping.
    subprocess.run(cmd, check=True)
    metrics = json.loads((output / "run/test/metrics.json").read_text())
    assert metrics["smoke_run"] is True and metrics["samples"] == 2
    print("Smoke integration and epoch-boundary resume passed. No benchmark accuracy is claimed.")


if __name__ == "__main__":
    main()
