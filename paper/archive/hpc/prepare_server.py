"""Safe archive extraction and source-integrity validation within the assigned root."""
from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import zipfile

ROOT = Path("/datastore/binhvp/phucdt")
GTSDB_SHA = "6144b38827acf3989bd7cd000a424c52cfd46a49da07e586439e25cf52995547"


@lru_cache(maxsize=512)
def safe_directory(name):
    directory = Path(name).resolve()
    if not directory.is_relative_to(ROOT):
        raise ValueError("Archive directory escaped assigned root")
    return directory


def safe_target(parent, name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Unsafe archive member {name}")
    target = safe_directory(str(parent / path.parent)) / path.name
    if target.is_symlink():
        raise ValueError("Refusing to overwrite a symlink in archive destination")
    return target


def unpack_images():
    archive = ROOT / "data/geoguessr_images.zip"
    marker = ROOT / "data/images_ready.json"
    if marker.exists():
        return
    with zipfile.ZipFile(archive) as z:
        if len(z.infolist()) != 49997:
            raise ValueError("Country archive must contain exactly 49,997 image entries")
        items = z.infolist()
        for item in items:
            if not item.filename.startswith("compressed_dataset/") or not item.filename.lower().endswith(".jpg"):
                raise ValueError("Unexpected member in country archive")
        # Avoid repeated NFS realpath/mkdir operations for every image.
        for directory in sorted({str(PurePosixPath(item.filename).parent) for item in items}):
            safe_directory(str(ROOT / "data" / directory)).mkdir(parents=True, exist_ok=True)

        def extract(item):
            target = safe_target(ROOT / "data", item.filename)
            try:
                if target.stat().st_size == item.file_size:
                    return  # Every image is SHA-checked against the frozen manifest below.
            except FileNotFoundError:
                pass
            temporary = target.with_suffix(target.suffix+".tmp")
            with z.open(item) as source, temporary.open("wb") as dest:
                while chunk := source.read(1024*1024):
                    dest.write(chunk)
            temporary.replace(target)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, _ in enumerate(pool.map(extract, items), 1):
                if i % 5000 == 0 or i == len(items):
                    print(f"Extracted country images {i}/{len(items)}", flush=True)
    from geobaseline.io import load_prepared, file_sha256, save_json
    labels, rows, _, summary = load_prepared(ROOT / "projects/geoguessr/artifacts/baseline124")
    def verify(row):
        if file_sha256(ROOT / "data/compressed_dataset" / row["relative_path"]) != row["sha256"]:
            raise ValueError(f"Corrupt or changed image: {row['relative_path']}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(verify, rows), 1):
            if i % 5000 == 0 or i == len(rows):
                print(f"Verified country images {i}/{len(rows)}", flush=True)
    save_json(marker, {"manifest_sha256": summary["manifest_sha256"], "images": len(rows), "labels": len(labels)})


def unpack_gtsdb():
    archive = ROOT / "data/gtsdb_mirror.zip"
    if hashlib.file_digest(archive.open("rb"), "sha256").hexdigest() != GTSDB_SHA:
        raise ValueError("GTSDB mirror checksum mismatch")
    # This mirror includes re-numbered test images and small cropped sign copies.
    # Extract ONLY the canonical 600 TRAIN scenes and corresponding annotations.
    # Test annotations are unavailable here: do not score unlabeled scenes as empty.
    destination = ROOT / "data/gtsdb_raw"
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        # Select a directory containing all 600 uniquely numbered training images.
        groups = {}
        for name in names:
            path = PurePosixPath(name)
            if path.suffix.lower() == ".ppm" and path.stem.isdigit():
                groups.setdefault(str(path.parent), []).append(name)
        candidates = [(parent, entries) for parent, entries in groups.items()
                      if {int(PurePosixPath(n).stem) for n in entries} == set(range(600))]
        if len(candidates) != 1:
            raise ValueError("Cannot identify canonical GTSDB 600 training images")
        parent, entries = candidates[0]
        gts = [n for n in names if PurePosixPath(n).name == "gt.txt"]
        compatible_gt = [n for n in gts if str(PurePosixPath(n).parent) == parent]
        if len(compatible_gt) != 1:
            raise ValueError(f"Cannot identify GTSDB training annotations: {compatible_gt}")
        for name in [*entries, compatible_gt[0]]:
            target = safe_target(destination, PurePosixPath(name).name)
            if not target.exists() or target.stat().st_size != z.getinfo(name).file_size:
                temporary = target.with_suffix(target.suffix+".tmp")
                temporary.write_bytes(z.read(name))
                temporary.replace(target)
        (destination / "source.json").write_text(json.dumps({"mirror": "https://huggingface.co/datasets/GlowBond/GTSDB",
            "revision": "0d1c1a77fce322ba23b57a5e3261fae934f5afe3", "sha256": GTSDB_SHA,
            "selected_images": parent, "selected_gt": compatible_gt[0]}, indent=2))
    print("GTSDB source unpacked", flush=True)


if __name__ == "__main__":
    unpack_gtsdb()
    unpack_images()
