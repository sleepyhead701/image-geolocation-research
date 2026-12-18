import numpy as np
from PIL import Image
import pytest
import torch

from geobaseline.data import EvaluationShardSampler, class_weights
from geobaseline.metrics import summarize
from geobaseline.preprocessing import FILL, mask_interface, prepare_image


def test_evaluation_shards_cover_each_sample_once_with_uneven_or_empty_shards():
    for n, world in [(7, 2), (1, 4), (0, 2), (10, 3)]:
        shards = [list(EvaluationShardSampler(range(n), rank, world)) for rank in range(world)]
        flattened = [i for shard in shards for i in shard]
        assert sorted(flattened) == list(range(n))
        assert all(len(shard) == len(EvaluationShardSampler(range(n), rank, world))
                   for rank, shard in enumerate(shards))


def test_metrics_do_not_count_unsupported_label_as_evaluated():
    cm = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 0]])
    support = [{"train": 1, "unique_images": n} for n in [3, 600, 1]]
    metrics, rows = summarize(cm, [2, 2, 0], [2, 2, 0], 8, ["A", "B", "C"], support)
    assert metrics["samples"] == 4
    assert metrics["evaluated_labels"] == 2
    assert metrics["unsupported_labels"] == ["C"]
    assert metrics["macro_f1_supported"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert metrics["top1_accuracy"] == 0.5 and metrics["top5_accuracy"] == 1
    assert rows[2]["f1"] is None and rows[2]["predicted_count"] == 1
    assert metrics["cohorts_by_unique_image_count"]["1-19"]["evaluated_labels"] == 1


def test_class_weights_are_bounded_and_normalized_on_train_counts():
    counts = torch.tensor([12014, 100, 1])
    weights = class_weights(counts)
    assert float((weights * counts).sum() / counts.sum()) == pytest.approx(1)
    assert float(weights.max() / weights.min()) <= 10.00001
    assert class_weights(counts, "none").tolist() == [1, 1, 1]
    with pytest.raises(ValueError):
        class_weights([0, 1])


def test_mask_covers_score_minimap_but_preserves_scene():
    for width, height in [(1536, 662), (1030, 703)]:
        image = Image.new("RGB", (width, height), (255, 0, 0))
        masked = mask_interface(image)
        assert masked.getpixel((width - 10, 20)) == FILL
        assert masked.getpixel((width - 10, height - 20)) == FILL
        assert masked.getpixel((width // 2, height // 3)) == (255, 0, 0)
        assert image.getpixel((width - 10, 20)) == (255, 0, 0)  # original untouched


def test_letterbox_keeps_the_full_horizontal_scene():
    image = Image.new("RGB", (200, 50), (255, 0, 0))
    result = prepare_image(image, 128, 64, mask_ui=False)
    assert result.size == (128, 64)
    assert result.getpixel((0, 32)) == result.getpixel((127, 32)) == (255, 0, 0)
    assert result.getpixel((64, 0)) == FILL

