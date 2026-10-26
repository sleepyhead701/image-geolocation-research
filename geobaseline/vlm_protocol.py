"""Published country-prediction protocol, separate from model inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOCOL_VERSION = 1
MODEL_ID = 'Qwen/Qwen3-VL-4B-Instruct'
MODEL_REVISION = 'ebb281ec70b05090aa6165b016eac8ec08e71b17'
PAPER_URL = 'https://arxiv.org/html/2604.16248v1'
AUTHOR_REPOSITORY = 'https://github.com/Fahim17/EarthVision26_55'
AUTHOR_REPOSITORY_REVISION = 'a9c3dbfd822eb929dcf94c6d4d97fb6aeab371de'

# This prompt is our implementation of section 3.1, not an author-released prompt.
PROMPT = (
    'Given this ground-level image, predict the five countries where it is most '
    'likely to have been taken, in descending order of likelihood. '
    'Return only a JSON object with a "predictions" key containing exactly five '
    'country names. Do not include explanations or Markdown.'
)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def build_prompt(labels, mode='unconstrained'):
    if mode == 'unconstrained':
        return PROMPT
    if mode == 'constrained':
        return PROMPT + ' Select countries only from this candidate list: ' + json.dumps(labels, ensure_ascii=False)
    raise ValueError('prompt_mode must be unconstrained or constrained.')


def parse_predictions(raw, labels):
    """Strict JSON schema; then filter invalid labels as specified in section 3.2.

    Whitespace trimming and requiring exactly five string entries are explicit
    implementation choices. No JSON repair, alias expansion or fuzzy matching.
    Invalid names are removed before Top-k, so the next valid name can become
    Top-1, following the paper's definition of P_k after filtering.
    """
    result = {'schema_valid': False, 'predictions': [], 'invalid_labels': [],
              'duplicate_predictions': False, 'parse_error': None}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as error:
        result['parse_error'] = f'invalid_json: {type(error).__name__}'
        return result
    if (not isinstance(value, dict) or not isinstance(value.get('predictions'), list)
            or len(value['predictions']) != 5
            or any(not isinstance(name, str) for name in value['predictions'])):
        result['parse_error'] = 'expected_exactly_five_country_strings'
        return result
    lookup = {label.casefold(): label for label in labels}
    result['schema_valid'] = True
    for name in value['predictions']:
        canonical = lookup.get(name.strip().casefold())
        if canonical is None:
            result['invalid_labels'].append(name)
        else:
            result['predictions'].append(canonical)
    result['duplicate_predictions'] = len(set(result['predictions'])) < len(result['predictions'])
    return result


def summarize_predictions(rows, labels, expected_samples):
    counts = {label: {'support': 0, 'predicted': 0, 'tp': 0, 'top5_correct': 0} for label in labels}
    correct = [0, 0, 0]
    invalid_schema = invalid_names = duplicates = errors = 0
    for row in rows:
        truth = row['label']
        counts[truth]['support'] += 1
        parsed = parse_predictions(row['raw_output'], labels)
        predictions = parsed['predictions'] if not row.get('error') else []
        invalid_schema += not parsed['schema_valid']
        invalid_names += len(parsed['invalid_labels'])
        duplicates += parsed['duplicate_predictions']
        errors += bool(row.get('error'))
        for i, k in enumerate((1, 3, 5)):
            correct[i] += truth in predictions[:k]
        if predictions:
            counts[predictions[0]]['predicted'] += 1
            counts[truth]['tp'] += predictions[0] == truth
        counts[truth]['top5_correct'] += truth in predictions[:5]
    per_class = []
    for label, value in counts.items():
        tp, support, predicted = value['tp'], value['support'], value['predicted']
        denominator = support + predicted
        per_class.append({'label': label, 'support': support, 'predicted_count': predicted,
                          'precision': tp / predicted if predicted else 0.0,
                          'recall': tp / support if support else None,
                          'f1': 2 * tp / denominator if support else None,
                          'top5_recall': value['top5_correct'] / support if support else None})
    n = len(rows)
    supported = [row['f1'] for row in per_class if row['support']]
    metrics = {'samples': n, 'expected_samples': expected_samples, 'complete': n == expected_samples,
               'top1_accuracy': correct[0] / n if n else None,
               'top3_accuracy': correct[1] / n if n else None,
               'top5_accuracy': correct[2] / n if n else None,
               'macro_f1_supported': sum(supported) / len(supported) if supported else None,
               'num_output_labels': len(labels), 'evaluated_labels': len(supported),
               'unsupported_labels': [row['label'] for row in per_class if not row['support']],
               'invalid_schema_samples': invalid_schema, 'invalid_country_names': invalid_names,
               'duplicate_prediction_samples': duplicates, 'image_error_samples': errors}
    return metrics, per_class


def read_journal(path, repair=False):
    """Recover only a torn trailing line; reject complete malformed records."""
    path = Path(path)
    if not path.exists():
        return []
    rows, offset = [], 0
    with path.open('rb') as handle:
        for line in handle:
            if not line.endswith(b'\n'):
                if repair:
                    with path.open('r+b') as writable:
                        writable.truncate(offset)
                break
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeError) as error:
                raise ValueError(f'Corrupt complete JSONL line in {path} at byte {offset}') from error
            offset += len(line)
    return rows
