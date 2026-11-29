import json
from pathlib import Path
import subprocess
import sys


def test_summary_reproduces_recorded_three_seed_results_and_rejects_duplicate_seed(tmp_path):
    root=Path(__file__).resolve().parents[1]
    reference=json.loads((root/'results/reference_metrics.json').read_text(encoding='utf8'))
    runs=[]
    for entry in reference['per_seed']:
        run=tmp_path/str(entry['seed']);(run/'test').mkdir(parents=True)
        metric={k:v for k,v in entry.items() if not k.startswith('macro_f1_') or k=='macro_f1_supported'}
        metric.update(samples=7504,num_output_labels=124,evaluated_labels=111,
                      manifest_sha256=reference['manifest_sha256'],
                      cohorts_by_unique_image_count={
                          g:{'macro_f1_supported':entry['macro_f1_'+g]} for g in ('1-19','20-99')})
        (run/'test/metrics.json').write_text(json.dumps(metric))
        runs.append(run)
    cmd=[sys.executable,str(root/'scripts/summarize_results.py'),'--runs',*map(str,runs),
         '--output',str(tmp_path/'summary')]
    done=subprocess.run(cmd,capture_output=True,text=True)
    assert done.returncode==0,done.stderr
    actual=json.loads((tmp_path/'summary/mean_std.json').read_text())
    assert actual['statistics']==reference['statistics']
    metric=json.loads((runs[1]/'test/metrics.json').read_text());metric['seed']=406
    (runs[1]/'test/metrics.json').write_text(json.dumps(metric))
    duplicate=subprocess.run(cmd,capture_output=True,text=True)
    assert duplicate.returncode!=0 and 'three different fixed seeds' in duplicate.stderr
