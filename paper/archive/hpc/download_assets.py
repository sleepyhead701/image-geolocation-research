"""Pinned public assets. Run after sourcing environment.sh; writes only in ROOT."""
from pathlib import Path
import hashlib
import urllib.request

ROOT = Path("/datastore/binhvp/phucdt")
ASSETS = [
    ("https://huggingface.co/datasets/GlowBond/GTSDB/resolve/0d1c1a77fce322ba23b57a5e3261fae934f5afe3/archive.zip",
     "data/gtsdb_mirror.zip", "6144b38827acf3989bd7cd000a424c52cfd46a49da07e586439e25cf52995547"),
    ("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
     "models/yolo11n.pt", "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    for url, relative, expected in ASSETS:
        target = ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != expected:
                raise ValueError(f"Existing asset checksum mismatch: {target}")
            continue
        partial = target.with_suffix(target.suffix+".part")
        with urllib.request.urlopen(url, timeout=90) as source, partial.open("wb") as dest:
            while chunk := source.read(1024*1024):
                dest.write(chunk)
        if digest(partial) != expected:
            raise ValueError(f"Downloaded asset checksum mismatch: {relative}")
        partial.replace(target)
    from torchvision.models import EfficientNet_B0_Weights, MobileNet_V3_Small_Weights
    EfficientNet_B0_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
    MobileNet_V3_Small_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
    print("Pinned assets are ready", flush=True)


if __name__ == "__main__":
    main()
