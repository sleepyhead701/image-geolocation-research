from collections import Counter
import pytest
from scripts.verify_results import compute, verify


def test_reference_counts_reproduce_benchmark():
    results = verify()
    assert len(results) == 7
    assert results["macro_f1_supported"]["mean"] == pytest.approx(0.657275082)


def test_invalid_counts_rejected():
    counts = [
        dict(label_id=i, support=1, predicted_top1=1, hit1=1, hit3=1, hit5=1) for i in range(124)
    ]
    counts[0]["hit3"] = 0
    with pytest.raises(ValueError, match="Invalid hit counts"):
        compute(counts, Counter(range(124)), Counter(range(124)))
