"""Aggregate the three fixed seeds; no selection based on test scores."""
import argparse
import json
from pathlib import Path
from statistics import mean,stdev


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs=3,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    metrics=[json.loads((r/'test/metrics.json').read_text(encoding='utf8')) for r in a.runs]
    manifest='ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
    if {m['seed'] for m in metrics}!={406,407,408}:raise ValueError('Expected three different fixed seeds')
    if len({m.get('variant') for m in metrics})!=1:
        raise ValueError('Cannot mix different evaluation variants')
    for m in metrics:
        if (m['manifest_sha256']!=manifest or m['samples']!=7504 or m['num_output_labels']!=124
                or m['evaluated_labels']!=111 or m.get('partial_evaluation') or m.get('smoke_run')):
            raise ValueError('Only complete evaluations of the same split can be aggregated')
    fields={k:[m[k] for m in metrics] for k in ('top1_accuracy','top3_accuracy','top5_accuracy','macro_f1_supported','weighted_f1')}
    for group in ('1-19','20-99'):
        fields['macro_f1_'+group]=[m['cohorts_by_unique_image_count'][group]['macro_f1_supported'] for m in metrics]
    result={'seeds':[406,407,408],'test_samples':7504,'manifest_sha256':manifest,
            'statistics':{k:{'mean':mean(v),'std':stdev(v)} for k,v in fields.items()}}
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'mean_std.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
