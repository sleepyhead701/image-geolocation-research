import hashlib
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from geobaseline.io import load_prepared, save_csv
from geobaseline.prepare import allocate_groups, assign_groups, prepare


@pytest.mark.parametrize("n,expected", [(1, {"train": 1}), (2, {"train": 1, "test": 1}),
                                        (3, {"train": 1, "val": 1, "test": 1}),
                                        (100, {"train": 70, "val": 15, "test": 15})])
def test_rare_group_policy(n, expected):
    from collections import Counter
    groups = [f"g{i}" for i in range(n)]
    result = allocate_groups(groups, 406)
    assert dict(Counter(result.values())) == expected
    assert result == allocate_groups(reversed(groups), 406)


def make_image(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.random.default_rng(seed).integers(0, 256, (32, 64, 3), dtype=np.uint8)
    Image.fromarray(image).save(path)


def test_prepare_deduplicates_quarantines_and_keeps_rare_labels(tmp_path):
    root = tmp_path / "images"
    seed = 0
    for label, n in [("A", 1), ("B", 2), ("C", 3), ("D", 10)]:
        for i in range(n):
            make_image(root / label / f"{i}.png", seed)
            seed += 1
    shutil.copyfile(root / "D/0.png", root / "D/duplicate.png")
    (root / "D/broken.jpg").write_bytes(b"not an image")
    before = hashlib.sha256((root / "D/0.png").read_bytes()).hexdigest()
    summary = prepare(root, tmp_path / "prepared", expected_classes=4, workers=2)
    labels, rows, support, saved = load_prepared(tmp_path / "prepared")
    assert labels == ["A", "B", "C", "D"]
    assert summary["raw_images"] == 18 and len(rows) == 16
    assert summary["removed_byte_duplicates"] == summary["excluded_corrupt_images"] == 1
    assert support[0]["policy"] == "train_only"
    assert int(support[0]["test"]) == int(support[0]["val"]) == 0
    assert support[1]["policy"] == "train_test_only"
    assert saved["class_coverage"] == {"train": 4, "val": 2, "test": 3}
    assert hashlib.sha256((root / "D/0.png").read_bytes()).hexdigest() == before
    hashes = {}
    for row in rows:
        assert row["sha256"] not in hashes
        hashes[row["sha256"]] = row["split"]
    with pytest.raises(ValueError, match="not empty"):
        prepare(root, tmp_path / "prepared", expected_classes=4)


def test_group_union_does_not_break_duplicate_links(tmp_path):
    rows = [{"relative_path": f"A/{name}.jpg", "label": "A", "sha256": digest}
            for name, digest in [("a", "x"), ("b", "y"), ("c", "y")]]
    path = tmp_path / "groups.csv"
    save_csv(path, [{"relative_path": "A/a.jpg", "group_id": "place"},
                   {"relative_path": "A/c.jpg", "group_id": "place"}], ["relative_path", "group_id"])
    assign_groups(rows, path)
    assert len({row["group_id"] for row in rows}) == 1
    assert set(allocate_groups({r["group_id"] for r in rows}, 406).values()) == {"train"}


def test_duplicate_with_conflicting_country_is_rejected():
    rows = [{"relative_path": f"{label}/a.jpg", "label": label, "sha256": "same"} for label in ["A", "B"]]
    with pytest.raises(ValueError, match="conflicting labels"):
        assign_groups(rows)


def test_split_fingerprint_detects_changes(tmp_path):
    root = tmp_path / "images"
    make_image(root / "A/a.png", 1)
    output = tmp_path / "prepared"
    prepare(root, output, expected_classes=1, workers=1)
    with (output / "manifest.csv").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="changed"):
        load_prepared(output)

