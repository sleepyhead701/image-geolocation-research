"""Metrics keep unsupported labels as null rather than treating them as tested."""
from __future__ import annotations

import numpy as np

BUCKETS = [("1-19", 1, 19), ("20-99", 20, 99), ("100-499", 100, 499), ("500+", 500, float("inf"))]


def summarize(confusion, correct3, correct5, nll_sum, labels, class_support):
    cm = np.asarray(confusion, dtype=np.int64)
    support, predicted, true_positive = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    correct3, correct5 = np.asarray(correct3), np.asarray(correct5)
    precision = np.divide(true_positive, predicted, out=np.zeros(len(labels), float), where=predicted > 0)
    recall = np.divide(true_positive, support, out=np.zeros(len(labels), float), where=support > 0)
    f1 = np.divide(2 * true_positive, support + predicted, out=np.zeros(len(labels), float), where=(support + predicted) > 0)
    valid = support > 0
    n = int(support.sum())
    if n == 0:
        raise ValueError("No evaluation samples. Choose a split with independent held-out data.")
    rows = []
    for i, label in enumerate(labels):
        rows.append({"label_id": i, "label": label,
                     "train_support": int(class_support[i]["train"]),
                     "unique_images": int(class_support[i]["unique_images"]),
                     "eval_support": int(support[i]), "predicted_count": int(predicted[i]),
                     "precision": float(precision[i]) if valid[i] else None,
                     "recall": float(recall[i]) if valid[i] else None,
                     "f1": float(f1[i]) if valid[i] else None,
                     "top3_accuracy": float(correct3[i] / support[i]) if valid[i] else None,
                     "top5_accuracy": float(correct5[i] / support[i]) if valid[i] else None})

    def cohort(mask):
        selected = mask & valid
        samples = int(support[mask].sum())
        return {"total_labels": int(mask.sum()), "evaluated_labels": int(selected.sum()), "samples": samples,
                "macro_f1_supported": float(f1[selected].mean()) if selected.any() else None,
                "top1_accuracy": float(true_positive[mask].sum() / samples) if samples else None,
                "top3_accuracy": float(correct3[mask].sum() / samples) if samples else None,
                "top5_accuracy": float(correct5[mask].sum() / samples) if samples else None}

    counts = np.array([int(r["unique_images"]) for r in class_support])
    majority = int(np.argmax([int(r["train"]) for r in class_support]))
    metrics = {"samples": n, "num_output_labels": len(labels), "evaluated_labels": int(valid.sum()),
               "label_coverage": float(valid.mean()),
               "unsupported_labels": [label for label, has_support in zip(labels, valid) if not has_support],
               "macro_f1_supported": float(f1[valid].mean()),
               "weighted_f1": float((f1 * support).sum() / n),
               "top1_accuracy": float(true_positive.sum() / n),
               "top3_accuracy": float(correct3.sum() / n), "top5_accuracy": float(correct5.sum() / n),
               "unweighted_nll": float(nll_sum / n),
               "train_majority_label": labels[majority], "majority_baseline_accuracy": float(support[majority] / n),
               "cohorts_by_unique_image_count": {name: cohort((counts >= low) & (counts <= high))
                                                 for name, low, high in BUCKETS},
               "macro_f1_definition": "Mean over labels with ground-truth evaluation support; predictions compete over all output labels. Cohort per-class F1 uses full confusion matrix, including false positives from other cohorts."}
    return metrics, rows

