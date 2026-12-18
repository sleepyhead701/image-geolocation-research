import io
import json
import zipfile
from pathlib import Path

import pytest

from geofusion.geopaper_assets import extract_adapter, RemoteZip
from geofusion.geopaper_protocol import (
    native_country, normalize_country, read_journal, score_predictions,
    rank_from_scores, bind_plan, benchmark, sample_seed,
)
from geofusion.geopaper_runtime import checked_local_api, canonical_legacy_keys
from geofusion.geopaper_native import finish_preflight


def test_reasoning_country_mentions_cannot_replace_explicit_answer():
    labels = ["France", "United States", "Vietnam"]
    text = '<think>France resembles Vietnam.</think><answer>country: United States\ncity: Boston</answer>'
    assert native_country(text, "globe", labels)[0] == 1
    assert native_country('{"reasons":"France","country":"Vietnam","city":"Hue"}', "georeasoner", labels)[0] == 2
    assert native_country("{'country':'France','city':'Paris','reasons':'Vietnam'}", "georeasoner", labels)[0] == 0
    assert native_country("Vietnam and France", "gaea", labels)[0] == -1


def test_aliases_are_explicit_territories_remain_distinct():
    labels = ["United States", "United Kingdom", "Aland", "Hong Kong", "China"]
    assert native_country("Boston, USA", "gaea", labels)[0] == 0
    assert native_country("Boston, USA", "gaea", labels, aliases=False)[0] == -1
    assert normalize_country("Åland Islands", labels) == 2
    assert normalize_country("Hong Kong", labels) == 3
    assert normalize_country("Honk Kong", labels) == -1
    assert normalize_country("U.S.A.", labels) == 0
    assert normalize_country("U.K.", labels) == 1
    assert normalize_country("U.S.A.", labels, aliases=False) == -1


def test_native_top5_is_missing_and_invalid_answers_stay_in_denominator():
    labels = ["France", "Vietnam"]
    support = [{"unique_images": 3}, {"unique_images": 40}]
    rows = [{"relative_path": "a.jpg", "sha256": "a", "label_id": "0"},
            {"relative_path": "b.jpg", "sha256": "b", "label_id": "1"}]
    pred = [{"index": i, "relative_path": r["relative_path"], "image_sha256": r["sha256"],
             "model": "gaea", "output": "Paris, France" if i == 0 else "not sure"}
            for i, r in enumerate(rows)]
    m, _ = score_predictions(rows, pred, labels, support, track="native")
    assert m["samples"] == 2 and m["top1_accuracy"] == .5 and m["top5_accuracy"] is None
    assert m["macro_f1_supported"] == .5
    with pytest.raises(ValueError):
        score_predictions(rows, pred[:1], labels, support, track="native")


def test_candidate_ranks_cannot_be_faked_or_partially_scored():
    assert rank_from_scores([1, 4, 4, 0, -1], list("abcde")) == [1, 2, 0, 3, 4]
    with pytest.raises(ValueError):
        rank_from_scores([float("nan")], ["x"])
    with pytest.raises(ValueError):
        rank_from_scores([0], ["x", "y"])


def test_journal_repairs_only_an_uncommitted_tail(tmp_path):
    records = [{"relative_path": "a.jpg", "sha256": "aa"}, {"relative_path": "b.jpg", "sha256": "bb"}]
    item = {"index": 0, "relative_path": "a.jpg", "image_sha256": "aa", "plan_hash": "p"}
    journal = tmp_path / "predictions.jsonl"
    committed = (json.dumps(item) + "\n").encode()
    journal.write_bytes(committed + b'{"incomplete')
    assert list(read_journal(journal, records, "p")) == [0]
    assert journal.read_bytes() == committed
    journal.write_bytes(b'broken\n')
    with pytest.raises(ValueError):
        read_journal(journal, records, "p")
    journal.write_bytes(committed * 2)
    with pytest.raises(ValueError):
        read_journal(journal, records, "p")


def test_old_results_cannot_be_reused_for_a_new_recipe(tmp_path):
    bind_plan(tmp_path, {"prompt": "native"})
    with pytest.raises(ValueError):
        bind_plan(tmp_path, {"prompt": "custom"})


def test_seeds_are_order_independent_and_never_use_country_label():
    a = {"sha256": "12345678" + "a"*56, "label_id": 0}
    b = {**a, "label_id": 99}
    assert sample_seed(406, a) == sample_seed(406, b)


def test_zip_extraction_never_runs_or_extracts_arbitrary_code(tmp_path):
    archive = tmp_path / "weights.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("train_loc/adapter_config.json", "{}")
        z.writestr("train_loc/adapter_model.bin", b"tensor bytes")
        z.writestr("train_loc/infer.py", "raise RuntimeError('must not run')")
        z.writestr("../../escape.py", "bad")
    output = tmp_path / "safe"
    hashes = extract_adapter(archive, output, "train_loc")
    assert set(hashes) == {"adapter_config.json", "adapter_model.bin"}
    assert not (output / "infer.py").exists() and not (tmp_path / "escape.py").exists()


def test_only_local_globe_server_is_allowed():
    assert checked_local_api("http://127.0.0.1:8017/v1/") == "http://127.0.0.1:8017/v1"
    for bad in ("https://example.com/v1", "http://external.example/v1", "http://user:pass@localhost/v1"):
        with pytest.raises(ValueError):
            checked_local_api(bad)


def test_legacy_wrapper_prefix_mapping_rejects_ambiguous_weights():
    assert canonical_legacy_keys({"base_model.model.base_model.model.layer": 3}) == {"layer": 3}
    with pytest.raises(ValueError):
        canonical_legacy_keys({"base_model.model.layer": 1, "layer": 2})


def test_completed_preflight_can_recover_its_marker_but_bad_parity_cannot(tmp_path):
    found = {i: {"cached_vs_full_forward": {"errors": [.001, .002, .003]}} for i in (0, 1)}
    finish_preflight(tmp_path, found, "guard", "plan", "likelihood124")
    check = json.loads((tmp_path / "preflight_complete.json").read_text())
    assert check["test_samples"] == 0 and check["guard_fingerprint"] == "guard"
    found[0]["cached_vs_full_forward"]["errors"][0] = float("nan")
    with pytest.raises(ValueError):
        finish_preflight(tmp_path, found, "guard", "plan", "likelihood124")


def test_real_split_and_predeclared_author_settings():
    root = Path(__file__).resolve().parents[1]
    labels, _, records, support, _ = benchmark(root / "artifacts/streetclip_visual_split_20261110")
    assert len(labels) == 124 and len(records) == 7504
    present = {int(r["label_id"]) for r in records}
    assert len(present) == 111
    assert sum(1 for r in records if int(support[int(r["label_id"])]["unique_images"]) < 20) == 36
    cfg = json.loads((root / "configs/geopaper_native_20261124.json").read_text(encoding="utf8"))
    g = cfg["models"]["globe"]
    assert g["generation"] == {"temperature": .1, "max_tokens": 512, "frequency_penalty": .7, "presence_penalty": .7}
    assert "<think>" in g["prompt"] and "<answer>" in g["prompt"]
    assert cfg["models"]["gaea"]["generation"]["max_new_tokens"] == 20
    assert not cfg["ranking_extension"]["uses_native_generated_answer"]
