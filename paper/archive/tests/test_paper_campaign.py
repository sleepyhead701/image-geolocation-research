import json
from pathlib import Path

import pytest

from geofusion.paper_campaign import MANIFEST, completed, run, save, validate
from geofusion.paper_native_country import answer_country, geoagent_country, load_author


def campaign(tmp_path):
    root = tmp_path / "allocation"
    root.mkdir()
    source = root / "source"
    source.mkdir()
    return {"root": str(root), "source": str(source), "output": str(root / "new_run"),
            "manifest_sha256": MANIFEST, "test_samples": 7504, "tasks": []}


def task(config, key):
    return {"key": key, "output": str(Path(config["output"]) / key),
            "prepare": [["python", "prepare.py"]], "evaluate": [["python", "evaluate.py"]]}


def test_completion_rejects_preflight_wrong_split_and_empty_marker(tmp_path):
    c = campaign(tmp_path)
    t = task(c, "model")
    p = Path(t["output"]) / "complete.json"
    assert not completed(t)
    save(p, {})
    with pytest.raises(ValueError, match="without test evidence"):
        completed(t)
    save(p, {"plan": {"preflight_only": True}, "metrics": {"samples": 2}})
    with pytest.raises(ValueError, match="preflight"):
        completed(t)
    save(p, {"metrics": {"samples": 7502, "manifest_sha256": MANIFEST}})
    with pytest.raises(ValueError, match="another split"):
        completed(t)


def test_completed_predictions_are_verified_before_reuse(tmp_path):
    from geofusion.paper_campaign import digest
    c = campaign(tmp_path)
    t = task(c, "model")
    p = Path(t["output"])
    p.mkdir(parents=True)
    journal = p / "predictions.jsonl"
    journal.write_text("saved predictions\n")
    save(p / "complete.json", {"metrics": {"samples": 7504, "manifest_sha256": MANIFEST,
                                           "predictions_sha256": digest(journal)}})
    assert completed(t)
    journal.write_text("changed\n")
    with pytest.raises(ValueError, match="changed"):
        completed(t)


def test_outputs_cannot_escape_allocation_or_overwrite_old_runs(tmp_path):
    c = campaign(tmp_path)
    t = task(c, "model")
    c["tasks"] = [t]
    validate(c)
    t["output"] = str(Path(c["root"]) / "old_run")
    with pytest.raises(ValueError, match="old output"):
        validate(c)


def test_failed_preparation_does_not_block_independent_models(tmp_path):
    c = campaign(tmp_path)
    c["tasks"] = [task(c, "unavailable"), task(c, "ready")]
    replies = iter([1, 0])
    state = run(c, "prepare", command_runner=lambda *args: next(replies))
    assert state["tasks"]["unavailable"]["status"] == "failed"
    assert state["tasks"]["ready"]["status"] == "complete"
    assert not state["all_requested_tasks_complete"]
    # The same campaign resumes without redownloading or repeating a failure.
    run(c, "prepare", command_runner=lambda *args: pytest.fail("repeated task"))


def test_evaluation_requires_a_real_completion_marker_and_preserves_failures(tmp_path):
    c = campaign(tmp_path)
    c["tasks"] = [task(c, "missing_weights"), task(c, "no_results")]
    save(Path(c["output"]) / "prepare_status.json", {"tasks": {
        "missing_weights": {"status": "failed"}, "no_results": {"status": "complete"}}})
    state = run(c, "evaluate", command_runner=lambda *args: 0)
    assert state["tasks"]["missing_weights"]["status"] == "blocked_preparation"
    assert state["tasks"]["no_results"]["status"] == "failed"
    assert not state["all_requested_tasks_complete"]


def test_hologeo_parser_uses_only_the_final_answer():
    text = '<Analyze>"country": "France"</Analyze><Answer>"country": "Vietnam", "city": "Hanoi"</Answer>'
    assert answer_country(text) == "Vietnam"
    assert answer_country('<Think>"country": "France"</Think>') is None
    assert answer_country('<Answer>"country": "Japan"') == "Japan"
    assert answer_country('<Answer>{"country":"France"}</Answer><Answer>{"country":"Brazil"}</Answer>') == "Brazil"


def test_author_source_is_checked_before_any_code_executes(tmp_path):
    path = tmp_path / "author.py"
    path.write_text("raise RuntimeError('must never execute')")
    with pytest.raises(ValueError, match="source changed"):
        load_author(path, "0" * 64)


def test_geoagent_country_comes_from_final_answer_only():
    assert geoagent_country('{"FinalAnswer":"Vietnam; Hanoi; A street"}') == "Vietnam"
    assert geoagent_country('{"ChainOfThought":{"Conclusion":"France"}}') is None
    assert geoagent_country('{"FinalAnswer":"United States; Virginia; Park"}') == "United States"
