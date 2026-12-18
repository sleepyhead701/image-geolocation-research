"""Independently recompute fixed-test metrics, without model inference or writes."""
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import sys

SAMPLES = 7504
ROOT = Path('/datastore/binhvp/DinhThienPhuc')
PREPARED = ROOT / 'projects/geobench_20261121_143145/artifacts/streetclip_visual_split_20261110'
EXPECTED = 'ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


assert sha(PREPARED / 'manifest.csv') == EXPECTED
labels = json.loads((PREPARED / 'labels.json').read_text())
ids = {label: i for i, label in enumerate(labels)}
with (PREPARED / 'manifest.csv').open(newline='') as handle:
    test = {r['relative_path']: r for r in csv.DictReader(handle) if r['split'] == 'test'}
with (PREPARED / 'class_support.csv').open(newline='') as handle:
    support = {int(r['label_id']): int(r['unique_images']) for r in csv.DictReader(handle)}
assert len(labels) == 124 and len(test) == SAMPLES

# Reuse only the declared, deterministic country parser; all metric arithmetic below is independent.
source = ROOT / 'projects/geographic_cue_pilot_20261210_review_v2/geofusion'
protocol = ast.parse((source / 'geopaper_protocol.py').read_text())
parser_functions = [node for node in protocol.body if
                    isinstance(node, ast.FunctionDef) and node.name in ['normalize_country', '_json_country']
                    or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ALIASES' for t in node.targets)]
exec(compile(ast.Module(body=parser_functions, type_ignores=[]), 'declared_country_parser', 'exec'))
explicit = ast.parse((source / 'georeasoner_output.py').read_text())
exec(compile(ast.Module(body=[node for node in explicit.body if isinstance(node, ast.FunctionDef)], type_ignores=[]),
             'explicit_country_parser', 'exec'))


def audited(metric_path):
    metric_path = Path(metric_path)
    saved = json.loads(metric_path.read_text())
    pred_path = metric_path.parent / 'predictions.csv'
    if not pred_path.exists():
        pred_path = metric_path.parent / 'predictions.jsonl'
    if not pred_path.exists():
        return {'path': str(metric_path), 'status': 'no_prediction_file'}
    native = saved.get('track') == 'native'
    rows = []
    with pred_path.open(newline='') as handle:
        if pred_path.suffix == '.csv':
            rows = list(csv.DictReader(handle))
        else:
            rows = [json.loads(line) for line in handle if line.strip()]
    assert len(rows) == SAMPLES, f'Incomplete prediction file: {len(rows)}'
    seen = set()
    gt, guesses, tp = [0]*124, [0]*124, [0]*124
    correct5, invalid, ranks = 0, 0, []
    for row in rows:
        path = row['relative_path']
        assert path in test and path not in seen, 'Identity mismatch or duplicate'
        seen.add(path)
        truth = test[path]
        if 'true_label' in row:
            assert row['true_label'] == truth['label'], 'Ground truth mismatch'
        if 'image_sha256' in row:
            assert row['image_sha256'] == truth['sha256'], 'Image SHA mismatch'
        if 'top5_labels' in row:
            ranked = [ids[label] for label in json.loads(row['top5_labels'])]
            assert len(ranked) == len(set(ranked)) == 5
            assert labels[ranked[0]] == row['predicted_label']
        elif 'top_ids' in row:
            ranked = json.loads(row['top_ids']) if isinstance(row['top_ids'], str) else row['top_ids']
        elif 'country_logprobs' in row:
            values = row['country_logprobs']
            assert len(values) == 124
            ranked = sorted(range(124), key=lambda i: (-float(values[i]), i))[:5]
        elif native:
            text = row['output']
            if saved.get('country_parser') == 'field_prefix_v1':
                country, _ = explicit_country(text)
            else:
                country = _json_country(text)
            ranked = [normalize_country(country, labels, aliases=saved.get('normalization') != 'exact')]
        else:
            raise ValueError('Unknown prediction schema: '+str(list(row)))
        assert ranked
        actual = int(truth['label_id'])
        guess = int(ranked[0])
        assert all(-1 <= int(v) < 124 for v in ranked)
        gt[actual] += 1
        if guess >= 0:
            guesses[guess] += 1
            tp[actual] += int(actual == guess)
        else:
            invalid += 1
        correct5 += int(actual in ranked[:5])
        ranks.append((path, ranked))
    assert seen == set(test)
    active = [i for i in range(124) if gt[i]]
    assert len(active) > 0
    f1 = [2*tp[i]/(gt[i]+guesses[i]) if gt[i]+guesses[i] else 0 for i in range(124)]
    result = {'top1_accuracy': sum(tp)/SAMPLES,
              'top5_accuracy': None if native else correct5/SAMPLES,
              'macro_f1_supported': mean(f1[i] for i in active)}
    for name, lo, hi in [('1-19',1,19),('20-99',20,99),('100-499',100,499),('500+',500,10**9)]:
        members = [i for i in active if lo <= support[i] <= hi]
        result['macro_f1_'+name] = mean(f1[i] for i in members)
    expected = {key: saved.get(key) for key in ['top1_accuracy','top5_accuracy','macro_f1_supported']}
    for name in ['1-19','20-99','100-499','500+']:
        if name in saved.get('cohorts_by_unique_image_count', {}):
            expected['macro_f1_'+name] = saved['cohorts_by_unique_image_count'][name]['macro_f1_supported']
    mismatches = {key: {'recomputed': result[key], 'saved': val} for key,val in expected.items()
                  if (val is None) != (result[key] is None) or val is not None and abs(result[key]-val)>1e-10}
    return {'path': str(metric_path), 'predictions': str(pred_path),
            'status': 'passed' if not mismatches else 'metric_mismatch',
            'samples': SAMPLES, 'supported_labels':len(active), 'invalid_top1': invalid,
            'recomputed':result, 'mismatches':mismatches,
            'metrics_sha256':sha(metric_path), 'predictions_sha256':sha(pred_path),
            'rank_identity_sha256':hashlib.sha256(json.dumps(sorted(ranks),separators=(',',':')).encode()).hexdigest()}



tasks=json.load(sys.stdin)
results=[];prepared_cache={}
for task in tasks:
 try:
  key=(task['prepared'],task['manifest'])
  if key not in prepared_cache:
   manifest=ROOT/'runs'/task['prepared']/task['manifest']
   with manifest.open(newline='') as handle:
    rr=list(csv.DictReader(handle))
   rr=[r for r in rr if r.get('split','test')=='test']
   prepared_cache[key]=({r['relative_path']:r for r in rr},sha(manifest))
  test,manifest_sha=prepared_cache[key];SAMPLES=task['samples']
  assert len(test)==SAMPLES
  value=audited(task['metrics']);value['dataset_manifest_sha256']=manifest_sha
  results.append(value)
 except Exception as exc:results.append({'path':task['metrics'],'status':'audit_error','error':type(exc).__name__+': '+str(exc)})
print(json.dumps({'checked_at_utc':datetime.now(timezone.utc).isoformat(),'results':results}))
