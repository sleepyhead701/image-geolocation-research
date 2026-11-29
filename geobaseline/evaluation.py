"""Export per-image and per-class evaluation artifacts."""
import json
from pathlib import Path
import numpy as np
from .io import save_json, save_csv

def export_report(output, metrics, per_class, confusion, predictions, records, labels, plots=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "metrics.json", metrics)
    save_csv(output / "per_class.csv", per_class, list(per_class[0]))
    matrix_rows = [{"true_label": label, **{other: int(confusion[i, j]) for j, other in enumerate(labels)}}
                   for i, label in enumerate(labels)]
    save_csv(output / "confusion_matrix.csv", matrix_rows, ["true_label", *labels])
    pairs = [{"true_label": labels[i], "predicted_label": labels[j], "count": int(confusion[i, j])}
             for i in range(len(labels)) for j in range(len(labels)) if i != j and confusion[i, j] > 0]
    pairs.sort(key=lambda row: (-row["count"], row["true_label"], row["predicted_label"]))
    save_csv(output / "confused_pairs.csv", pairs, ["true_label", "predicted_label", "count"])
    prediction_rows = []
    for prediction in predictions:
        record = records[prediction["index"]]
        ids, scores = prediction["top_ids"], prediction["top_scores"]
        prediction_rows.append({"relative_path": record["relative_path"], "true_label": record["label"],
                                "predicted_label": labels[ids[0]], "top1_score": scores[0],
                                "top5_labels": json.dumps([labels[i] for i in ids], ensure_ascii=False),
                                "top5_scores": json.dumps(scores), "correct_top1": ids[0] == int(record["label_id"])})
    save_csv(output / "predictions.csv", prediction_rows,
             ["relative_path", "true_label", "predicted_label", "top1_score", "top5_labels", "top5_scores", "correct_top1"])
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        support = confusion.sum(axis=1, keepdims=True)
        normalized = np.divide(confusion, support, out=np.zeros_like(confusion, dtype=float), where=support > 0)
        fig, ax = plt.subplots(figsize=(18, 16))
        graph = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5)
        ax.set_yticks(range(len(labels)), labels, fontsize=5)
        ax.set(xlabel="Predicted label", ylabel="Ground truth", title="Confusion matrix (row normalized; empty rows have no test data)")
        fig.colorbar(graph, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(output / "confusion_matrix.png", dpi=140)
        plt.close(fig)
