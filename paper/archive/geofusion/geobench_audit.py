"""Recompute all five reported scores from committed per-image predictions."""
import csv
import json
from pathlib import Path

from geobaseline.io import file_sha256,load_prepared
from .geobench_metrics import ranked_metrics


def read_predictions(directory,rows,labels):
    directory=Path(directory)
    expected={r['relative_path']:r for r in rows}
    if len(expected)!=len(rows):raise ValueError('Repeated manifest path')
    lookup={label:i for i,label in enumerate(labels)}
    journal=directory/'predictions.jsonl'
    path=journal if journal.exists() else directory/'predictions.csv'
    found={}
    if path.suffix=='.jsonl':
        data=path.read_bytes()
        if not data.endswith(b'\n'):raise ValueError('Prediction journal has an uncommitted tail')
        entries=[json.loads(line) for line in data.splitlines()]
    else:
        with path.open(encoding='utf8',newline='') as f:entries=list(csv.DictReader(f))
    for entry in entries:
        relative=entry['relative_path']
        if relative not in expected or relative in found:
            raise ValueError('Missing, foreign or duplicated prediction path')
        row=expected[relative]
        if 'image_sha256' in entry and entry['image_sha256']!=row['sha256']:
            raise ValueError('Prediction image checksum differs from manifest')
        if path.suffix=='.jsonl' and (not isinstance(entry['index'],int)
                or not 0<=entry['index']<len(rows) or rows[entry['index']]['relative_path']!=relative):
            raise ValueError('Prediction index differs from manifest order')
        if 'top_ids' in entry:
            ids=json.loads(entry['top_ids']) if isinstance(entry['top_ids'],str) else entry['top_ids']
        else:
            ids=[lookup[label] for label in json.loads(entry['top5_labels'])]
            if entry['true_label']!=row['label'] or entry['predicted_label']!=labels[ids[0]]:
                raise ValueError('Exported label differs from its saved ranking or manifest')
        if (not isinstance(ids,list) or len(ids)!=5
                or any(type(i) is not int or not -1<=i<len(labels) for i in ids)):
            raise ValueError('Prediction rank is not five valid IDs or unknown slots')
        found[relative]=ids
    if set(found)!=set(expected):raise ValueError('Prediction file does not cover every test image exactly once')
    return [found[r['relative_path']] for r in rows],path


def audit_predictions(records,prepared):
    # The same protected manifest supplies ground truth; prediction CSV labels
    # are never accepted as the authoritative targets.
    labels,rows,support,summary=load_prepared(prepared)
    from .geobench_report import MANIFEST,validate_metrics
    if summary['manifest_sha256']!=MANIFEST:raise ValueError('Audit split differs from the benchmark')
    rows=[r for r in rows if r['split']=='test']
    if len(rows)!=7504 or len(labels)!=124:raise ValueError('Audit requires the full test and label vocabulary')
    targets=[int(r['label_id']) for r in rows];proof=[]
    for record in records:
        output=Path(record['output'])
        for metric in record['metrics']:
            if record['key']=='ours':directory=output/f'seed_{metric["seed"]}'/'test'
            elif record['kind']=='foundation_supervised':
                complete=json.loads((output/'complete.json').read_text())
                directory=output/complete['chosen_head']/f'seed_{metric["seed"]}'/'test'
            else:directory=output
            ids,path=read_predictions(directory,rows,labels)
            digest=file_sha256(path)
            if metric.get('predictions_sha256',digest)!=digest:
                raise ValueError('Committed prediction checksum changed')
            computed,_=ranked_metrics(targets,ids,labels,support)
            computed['manifest_sha256']=MANIFEST
            reported=validate_metrics(metric);replayed=validate_metrics(computed)
            if any(abs(reported[key]-replayed[key])>1e-10 for key in reported):
                raise ValueError('Five metrics cannot be reproduced from predictions: '+str(path))
            proof.append({'model':record['key'],'seed':metric.get('seed'),
                'prediction_path':str(path),'prediction_sha256':digest,'images':len(ids),
                'five_metrics_reproduced':True})
    return {'manifest_sha256':MANIFEST,'test_samples':len(rows),'audited_results':len(proof),
        'policy':'No samples dropped or ranks repaired; ground truth taken only from the protected manifest',
        'results':proof}
