"""Read-only inventory, image sampling and exact duplicate audit for CS406.

Run from any directory: python analysis/inspect_dataset.py [--hash-all]
Original dataset files are never changed. Outputs go beside this script.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics

from PIL import Image, ImageDraw, ImageFont, ImageOps, __version__ as pillow_version


# The host Python has an old Pillow build that faults inside FreeType on
# Python 3.12. Use the bundled workspace runtime (Pillow 12+) for this audit.
if tuple(int(part) for part in pillow_version.split(".")[:2]) < (10, 0):
    raise RuntimeError("Use Pillow >=10 or the bundled Codex workspace Python runtime.")


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent / "compressed_dataset"


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def make_contact_sheet(labels, name, images_per_label=3):
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    sheet = Image.new("RGB", (1280, len(labels) * 240), "#eceff2")
    draw = ImageDraw.Draw(sheet)
    occurrences = Counter()
    for row, label in enumerate(labels):
        paths = sorted((ROOT / label).glob("*.jpg"))
        random.Random(406).shuffle(paths)
        start = occurrences[label] * images_per_label
        chosen = paths[start:start + images_per_label]
        occurrences[label] += 1
        for col, path in enumerate(chosen):
            with Image.open(path) as im:
                thumb = ImageOps.contain(im.convert("RGB"), (420, 210))
                sheet.paste(thumb, (col * 426 + (420 - thumb.width) // 2, row * 240 + 28))
                draw.text((col * 426 + 6, row * 240 + 4),
                          f"{label} | {path.stem} | {im.width}x{im.height}",
                          fill="black", font=font)
    sheet.save(OUT / name, quality=90)


def digest(path):
    try:
        with path.open("rb") as f:
            value = hashlib.file_digest(f, "sha256").hexdigest()
        return str(path.relative_to(ROOT)), value, None
    except Exception as exc:
        return str(path.relative_to(ROOT)), None, str(exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hash-all", action="store_true")
    args = parser.parse_args()
    paths = sorted(p for p in ROOT.rglob("*") if p.is_file())
    groups = defaultdict(list)
    for path in paths:
        groups[path.relative_to(ROOT).parts[0]].append(path)
    rows = [{"label": label, "count": len(items),
             "bytes": sum(p.stat().st_size for p in items),
             "examples": [str(p.relative_to(ROOT)) for p in items[:3]]}
            for label, items in sorted(groups.items())]
    counts = [row["count"] for row in rows]
    inventory = {
        "root": str(ROOT), "num_labels": len(rows), "num_files": len(paths),
        "total_bytes": sum(row["bytes"] for row in rows),
        "extensions": dict(Counter(p.suffix.lower() for p in paths)),
        "median_class_size": statistics.median(counts),
        "classes_under_20": sum(n < 20 for n in counts),
        "classes_at_least_500": sum(n >= 500 for n in counts),
        "top10_share": sum(sorted(counts, reverse=True)[:10]) / len(paths),
        "countries": rows,
    }
    write_json("dataset_inventory.json", inventory)
    with (OUT / "country_counts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "image_count", "bytes"])
        writer.writerows((r["label"], r["count"], r["bytes"])
                         for r in sorted(rows, key=lambda r: -r["count"]))
    print(json.dumps({k: v for k, v in inventory.items() if k != "countries"}), flush=True)

    sizes, modes, exif_tags = Counter(), Counter(), Counter()
    records, errors = [], []
    for label, items in sorted(groups.items()):
        for path in random.Random(406).sample(items, min(5, len(items))):
            try:
                with Image.open(path) as im:
                    im.load()
                    tags = list(im.getexif().keys())
                    sizes[f"{im.width}x{im.height}"] += 1
                    modes[im.mode] += 1
                    exif_tags.update(map(str, tags))
                    records.append({"path": str(path.relative_to(ROOT)),
                                    "width": im.width, "height": im.height,
                                    "exif_keys": tags})
            except Exception as exc:
                errors.append({"path": str(path.relative_to(ROOT)), "error": str(exc)})
    audit = {"sample_count": len(records), "sizes": dict(sizes), "modes": dict(modes),
             "exif_tag_counts": dict(exif_tags), "errors": errors, "samples": records}
    write_json("image_sample_audit.json", audit)
    print(json.dumps({k: v for k, v in audit.items() if k != "samples"}), flush=True)

    make_contact_sheet(["Japan", "Thailand", "Singapore", "Malaysia", "Indonesia", "Vietnam"],
                       "contact_sheet_1.jpg")
    make_contact_sheet(["United States", "Canada", "Australia", "New Zealand", "United Kingdom", "France"],
                       "contact_sheet_2.jpg")
    make_contact_sheet(["Brazil", "South Africa"], "contact_sheet_3.jpg")
    make_contact_sheet(["Vietnam"] * 5, "vietnam_overview.jpg", images_per_label=3)
    print("Contact sheets saved.", flush=True)

    if args.hash_all:
        by_hash = defaultdict(list)
        hash_errors = []
        with (OUT / "sha256_manifest.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["relative_path", "sha256"])
            with ThreadPoolExecutor(max_workers=8) as pool:
                for i, (name, value, error) in enumerate(pool.map(digest, paths), start=1):
                    if error:
                        hash_errors.append({"path": name, "error": error})
                    else:
                        by_hash[value].append(name)
                        writer.writerow([name, value])
                    if i % 10000 == 0:
                        print(f"Hashed {i}/{len(paths)}", flush=True)
        duplicates = [names for names in by_hash.values() if len(names) > 1]
        result = {
            "files_scanned": len(paths), "unique_byte_hashes": len(by_hash),
            "duplicate_groups": len(duplicates),
            "extra_duplicate_files": sum(len(group) - 1 for group in duplicates),
            "cross_label_groups": sum(len({Path(name).parts[0] for name in group}) > 1
                                      for group in duplicates),
            "errors": hash_errors, "groups": duplicates,
        }
        write_json("exact_duplicates.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "groups"}), flush=True)


if __name__ == "__main__":
    main()
