"""Validate, hash, deduplicate and split images without modifying the originals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import random

from PIL import Image, ImageOps

from .io import file_sha256, read_csv, save_csv, save_json

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MANIFEST_FIELDS = ["relative_path", "label", "label_id", "split", "group_id", "sha256", "width", "height"]


def inspect_image(args):
    root, path = args
    relative = path.relative_to(root).as_posix()
    try:
        # Hash and fully decode the same bytes: no reliance on an outdated hash cache.
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            image.load()
            width, height = image.size
        return {"relative_path": relative, "label": path.relative_to(root).parts[0],
                "sha256": hashlib.sha256(data).hexdigest(), "width": width, "height": height}, None
    except Exception as exc:
        return None, {"relative_path": relative, "error": str(exc)}


def allocate_groups(group_ids, seed, val_fraction=0.15, test_fraction=0.15):
    """Split INDEPENDENT GROUPS. Singletons are train-only; two groups have no val."""
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("val/test fractions must be positive and sum to less than one.")
    ids = sorted(group_ids)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    if n == 0:
        raise ValueError("A class has no independent groups.")
    if n == 1:
        return {ids[0]: "train"}
    if n == 2:
        return {ids[0]: "train", ids[1]: "test"}
    n_val = max(1, int(n * val_fraction + 0.5))
    n_test = max(1, int(n * test_fraction + 0.5))
    while n_val + n_test >= n:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        else:
            n_test -= 1
    return {group: ("val" if i < n_val else "test" if i < n_val + n_test else "train")
            for i, group in enumerate(ids)}


def assign_groups(records, groups_csv=None):
    """Union byte duplicates and optional user supplied panorama/location groups."""
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    by_path = {r["relative_path"]: i for i, r in enumerate(records)}
    seen_hash, seen_group = {}, {}
    for i, row in enumerate(records):
        old = seen_hash.setdefault(row["sha256"], i)
        if records[old]["label"] != row["label"]:
            raise ValueError(f"Identical image has conflicting labels: {records[old]['relative_path']} / {row['relative_path']}")
        union(i, old)
    if groups_csv:
        seen_paths = set()
        for entry in read_csv(groups_csv):
            name = entry["relative_path"].replace("\\", "/")
            if name not in by_path or name in seen_paths or not entry["group_id"].strip():
                raise ValueError(f"Unknown/duplicate path or empty group in groups CSV: {name}")
            seen_paths.add(name)
            i = by_path[name]
            old = seen_group.setdefault(entry["group_id"], i)
            if records[old]["label"] != records[i]["label"]:
                raise ValueError(f"User group spans conflicting labels: {entry['group_id']}")
            union(i, old)
    for i, row in enumerate(records):
        representative = records[find(i)]["relative_path"]
        row["group_id"] = hashlib.sha256(representative.encode()).hexdigest()[:24]


def prepare(data_root, output, expected_classes=124, seed=406, workers=8,
            val_fraction=0.15, test_fraction=0.15, groups_csv=None):
    root, output = Path(data_root).resolve(), Path(output).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    if output == root or root in output.parents:
        raise ValueError("Put preparation outputs outside the image dataset directory.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output is not empty. Use a new directory to preserve the fixed split.")
    labels = sorted(p.name for p in root.iterdir() if p.is_dir())
    if expected_classes and len(labels) != expected_classes:
        raise ValueError(f"Expected {expected_classes} label folders, found {len(labels)}. Check --data-root.")
    paths = sorted((p for label in labels for p in (root / label).rglob("*")
                    if p.is_file() and p.suffix.lower() in EXTENSIONS),
                   key=lambda p: p.relative_to(root).as_posix())
    if not paths:
        raise ValueError("No supported images found.")
    records, errors = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (row, error) in enumerate(pool.map(inspect_image, ((root, p) for p in paths)), 1):
            if error:
                errors.append(error)
            else:
                records.append(row)
            if i % 5000 == 0:
                print(f"Validated and hashed {i}/{len(paths)} images", flush=True)
    assign_groups(records, groups_csv)
    kept, duplicates, canonical = [], [], {}
    for row in records:
        if row["sha256"] in canonical:
            duplicates.append({"relative_path": row["relative_path"], "duplicate_of": canonical[row["sha256"]]})
        else:
            canonical[row["sha256"]] = row["relative_path"]
            kept.append(row)
    class_ids = {label: i for i, label in enumerate(labels)}
    by_label = defaultdict(list)
    for row in kept:
        by_label[row["label"]].append(row)
    empty = [label for label in labels if not by_label[label]]
    if empty:
        raise ValueError(f"Labels without valid unique images: {empty}. Correct data before training.")
    raw_counts = Counter(path.relative_to(root).parts[0] for path in paths)
    valid_counts = Counter(row["label"] for row in records)
    support = []
    for label in labels:
        items = by_label[label]
        groups = {row["group_id"] for row in items}
        assignments = allocate_groups(groups, seed + class_ids[label], val_fraction, test_fraction)
        for row in items:
            row["label_id"] = class_ids[label]
            row["split"] = assignments[row["group_id"]]
        counts = Counter(row["split"] for row in items)
        n = len(groups)
        support.append({"label_id": class_ids[label], "label": label, "raw_images": raw_counts[label],
                        "valid_images": valid_counts[label], "unique_images": len(items), "groups": n,
                        "train": counts["train"], "val": counts["val"], "test": counts["test"],
                        "policy": "train_only" if n == 1 else "train_test_only" if n == 2 else "train_val_test"})
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "labels.json", labels)
    save_csv(output / "manifest.csv", kept, MANIFEST_FIELDS)
    save_csv(output / "class_support.csv", support, list(support[0]))
    save_csv(output / "duplicates.csv", duplicates, ["relative_path", "duplicate_of"])
    save_csv(output / "image_errors.csv", errors, ["relative_path", "error"])
    summary = {"data_root_at_preparation": str(root), "seed": seed, "num_classes": len(labels),
               "raw_images": len(paths), "valid_images": len(records), "kept_images": len(kept),
               "excluded_corrupt_images": len(errors), "removed_byte_duplicates": len(duplicates),
               "val_fraction": val_fraction, "test_fraction": test_fraction,
               "split_unit": "independent group; approximate fractions by group count",
               "split_counts": dict(Counter(r["split"] for r in kept)),
               "class_coverage": {s: sum(int(r[s]) > 0 for r in support) for s in ("train", "val", "test")},
               "grouping": "SHA256 + supplied groups" if groups_csv else "SHA256 only",
               "geographic_independence_verified": False,
               "limitation": "Near-duplicate/same-place images may remain. Supply reviewed groups with --groups-csv.",
               "manifest_sha256": file_sha256(output / "manifest.csv"),
               "labels_sha256": file_sha256(output / "labels.json"),
               "support_sha256": file_sha256(output / "class_support.csv")}
    save_json(output / "summary.json", summary)
    print(f"Prepared {len(kept)} images / {len(labels)} labels: {summary['split_counts']}", flush=True)
    print(f"Classes represented: {summary['class_coverage']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-classes", type=int, default=124)
    parser.add_argument("--seed", type=int, default=406)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--groups-csv", help="Optional relative_path,group_id CSV for reviewed place/near-duplicate groups")
    args = parser.parse_args()
    prepare(**vars(args))


if __name__ == "__main__":
    main()

