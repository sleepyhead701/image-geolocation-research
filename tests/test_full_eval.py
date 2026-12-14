from types import SimpleNamespace
import pytest
import torch
from geobaseline.io import load_json
from geofusion import full_eval as task


def test_report_uses_only_test_rows_and_does_not_overwrite(monkeypatch, tmp_path):
    labels, rows, support, _ = task.verify_split(task.SPLIT)
    pair = SimpleNamespace(labels=labels, seed=406, local_weight=0.5, dense_weight=0.75)

    def loader(root, records):
        assert all(r["split"] == "test" for r in records)
        return records

    monkeypatch.setattr(task, "RawImages", loader)
    monkeypatch.setattr(task, "DataLoader", lambda data, **kw: [(data, list(range(len(data))))])

    def fake(pair, model, processor, batch, device):
        return torch.arange(5).repeat(len(batch), 1), torch.zeros(len(batch), 5)

    monkeypatch.setattr(task, "predict_batch", fake)
    args = (pair, None, None, torch.device("cpu"), tmp_path, task.SPLIT, tmp_path / "test", 0)
    result = task.evaluate_test(*args)
    assert result["samples"] == 7504 and result["evaluated_labels"] == 111
    assert result["candidate_count"] == 10 and result["returned_predictions"] == 5
    assert result["top1_accuracy"] == int(support[0]["test"]) / 7504
    assert load_json(tmp_path / "test" / "metrics.json") == result
    with pytest.raises(FileExistsError):
        task.evaluate_test(*args)
