import json

import pytest

from geobaseline.vlm_protocol import build_prompt, parse_predictions, read_journal, summarize_predictions

LABELS = ['France', 'Germany', 'Japan', 'United States', 'Vietnam']


def test_unconstrained_prompt_contains_neither_candidate_names_nor_label_paths():
    prompt = build_prompt(LABELS)
    assert all(label not in prompt for label in LABELS)
    assert all(label in build_prompt(LABELS, 'constrained') for label in LABELS)


@pytest.mark.parametrize('text', ['not json', '```json\n{"predictions": []}\n```',
                                  '{}', '{"predictions": ["France"]}',
                                  '{"predictions": [1,2,3,4,5]}'])
def test_bad_schema_is_incorrect_without_repair(text):
    parsed = parse_predictions(text, LABELS)
    assert not parsed['schema_valid'] and parsed['predictions'] == []


def test_exact_matching_filters_invalid_names_before_top_k_without_alias_expansion():
    result = parse_predictions(json.dumps({'predictions': ['USA', ' france ', 'JAPAN', 'Atlantis', 'Vietnam']}), LABELS)
    assert result['predictions'] == ['France', 'Japan', 'Vietnam']
    assert result['invalid_labels'] == ['USA', 'Atlantis']
    assert result['schema_valid']


def test_duplicates_retain_rank_and_invalid_json_remains_in_denominator():
    valid = json.dumps({'predictions': ['France', 'France', 'Japan', 'Germany', 'Vietnam']})
    rows = [{'label': 'France', 'raw_output': valid, 'error': None},
            {'label': 'France', 'raw_output': 'bad JSON', 'error': None}]
    metrics, per_class = summarize_predictions(rows, LABELS, 3)
    assert metrics['samples'] == 2 and metrics['complete'] is False
    assert metrics['top1_accuracy'] == 0.5
    assert metrics['macro_f1_supported'] == pytest.approx(2 / 3)
    assert metrics['invalid_schema_samples'] == 1 and metrics['duplicate_prediction_samples'] == 1
    assert per_class[0]['support'] == 2
    assert per_class[1]['f1'] is None


def test_journal_recovers_torn_tail_but_rejects_corrupt_complete_lines(tmp_path):
    journal = tmp_path / 'rank0.jsonl'
    journal.write_bytes(b'{"index": 0}\n{"index":')
    assert read_journal(journal) == [{'index': 0}]
    assert journal.read_bytes().endswith(b':')
    assert read_journal(journal, repair=True) == [{'index': 0}]
    assert journal.read_bytes() == b'{"index": 0}\n'
    journal.write_bytes(b'{"index": 0}\nnot-json\n')
    with pytest.raises(ValueError, match='Corrupt complete'):
        read_journal(journal, repair=True)
