"""Recompute the five test metrics and two cohort F1 scores using only the standard library."""

import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68"
SEEDS = (406, 407, 408)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, key):
    check(
        math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10),
        f"Mismatch for {key}: {actual} vs {expected}",
    )


def compute(counts, truth, unique):
    n = sum(truth.values())
    check(
        len(counts) == 124 and [r["label_id"] for r in counts] == list(range(124)),
        "Expected 124 ordered classes",
    )
    check(sum(r["predicted_top1"] for r in counts) == n, "Inconsistent total predictions")
    f1 = {}
    for r in counts:
        c, support, predicted = r["label_id"], r["support"], r["predicted_top1"]
        check(support == truth[c], f"Incorrect test support for class {c}")
        check(
            0 <= r["hit1"] <= r["hit3"] <= r["hit5"] <= support and r["hit1"] <= predicted,
            f"Invalid hit counts for class {c}",
        )
        if support:
            f1[c] = 2 * r["hit1"] / (support + predicted)
    metrics = {f"top{k}_accuracy": sum(r[f"hit{k}"] for r in counts) / n for k in (1, 3, 5)}
    metrics["macro_f1_supported"] = mean(f1.values())
    metrics["weighted_f1"] = sum(truth[c] * v for c, v in f1.items()) / n
    for lo, hi in ((1, 19), (20, 99)):
        metrics[f"macro_f1_{lo}-{hi}"] = mean(v for c, v in f1.items() if lo <= unique[c] <= hi)
    return metrics


def verify(root=ROOT):
    result_dir = root / "results"
    ref = json.loads((result_dir / "reference_metrics.json").read_text(encoding="utf-8"))
    manifest = root / "metadata/split/manifest.csv"
    counts = result_dir / "class_counts.csv"
    check(
        sha256(manifest.read_bytes()).hexdigest() == ref["manifest_sha256"] == MANIFEST,
        "Unexpected split",
    )
    check(sha256(counts.read_bytes()).hexdigest() == ref["counts_sha256"], "Class counts changed")
    unique, truth = Counter(), Counter()
    for r in rows(manifest):
        c = int(r["label_id"])
        unique[c] += 1
        if r["split"] == "test":
            truth[c] += 1
    check(
        len(unique) == ref["output_labels"] == 124
        and sum(truth.values()) == ref["test_samples"] == 7504
        and len(truth) == ref["test_supported_labels"] == 111,
        "Unexpected test coverage",
    )
    for name in ("1-19", "20-99"):
        lo, hi = map(int, name.split("-"))
        group = [truth[c] for c in truth if lo <= unique[c] <= hi]
        check(
            ref["cohorts"][name] == {"images": sum(group), "supported_labels": len(group)},
            "Incorrect cohort sizes",
        )
    records = [{k: int(v) for k, v in r.items()} for r in rows(counts)]
    check(
        Counter(r["seed"] for r in records) == {s: 124 for s in SEEDS}
        and tuple(ref["seeds"]) == SEEDS,
        "Unexpected seeds",
    )
    runs = []
    for seed, entry in zip(SEEDS, ref["per_seed"], strict=True):
        check(seed == entry["seed"], "Incorrect reference seed")
        scores = compute([r for r in records if r["seed"] == seed], truth, unique)
        for key, value in scores.items():
            compare(value, entry[key], f"{seed}/{key}")
        runs.append(scores)
    statistics = {}
    for key in runs[0]:
        series = [r[key] for r in runs]
        statistics[key] = {"mean": mean(series), "std": stdev(series)}
        for stat, value in statistics[key].items():
            compare(value, ref["statistics"][key][stat], f"{key}/{stat}")
    return statistics


if __name__ == "__main__":
    for name, stats in verify().items():
        print(f"{name:24s} {100 * stats['mean']:8.4f}%  (sample SD {100 * stats['std']:.4f} pp)")
