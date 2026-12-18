from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_prepared(directory):
    directory = Path(directory)
    labels = load_json(directory / "labels.json")
    summary = load_json(directory / "summary.json")
    if file_sha256(directory / "manifest.csv") != summary["manifest_sha256"]:
        raise ValueError("manifest.csv changed after preparation; create a new prepared dataset.")
    if file_sha256(directory / "labels.json") != summary["labels_sha256"]:
        raise ValueError("labels.json changed after preparation.")
    rows = read_csv(directory / "manifest.csv")
    seen_paths, group_splits = set(), {}
    for row in rows:
        path = Path(row["relative_path"])
        if path.is_absolute() or ".." in path.parts or row["relative_path"] in seen_paths:
            raise ValueError(f"Unsafe/duplicate manifest path: {path}")
        seen_paths.add(row["relative_path"])
        label_id = int(row["label_id"])
        if labels[label_id] != row["label"] or row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"Invalid manifest row: {path}")
        previous = group_splits.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"Group crosses splits: {row['group_id']}")
    support = read_csv(directory / "class_support.csv")
    if file_sha256(directory / "class_support.csv") != summary["support_sha256"]:
        raise ValueError("class_support.csv changed after preparation.")
    if len(support) != len(labels) or len(rows) != summary["kept_images"]:
        raise ValueError("Prepared metadata is inconsistent.")
    return labels, rows, support, summary

