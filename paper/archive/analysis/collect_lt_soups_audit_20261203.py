"""Collect read-only evidence for job 237631, without changing its artifacts."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from check_clahe_ltsoups_results import query

REMOTE = r'''
import csv, hashlib, json
from pathlib import Path
root=Path('/datastore/binhvp/DinhThienPhuc')
run=root/'runs/lt_soups_geolocation_20261201_171212'
source=root/'projects/geoguessr_lt_soups_geolocation_20261201_171212'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
result={'run':str(run),'source':str(source),'files':{},'checkpoints':{},'source_files':{}}
for p in sorted(run.rglob('*')):
 if not p.is_file():continue
 relative=p.relative_to(run).as_posix()
 if '/features/' in '/'+relative or '/test/' in '/'+relative:continue
 if p.suffix=='.json':result['files'][relative]=json.loads(p.read_text())
 elif p.suffix=='.csv':
  with p.open(newline='') as f:result['files'][relative]=list(csv.DictReader(f))
 elif p.suffix=='.pt':
  stat=p.stat();result['checkpoints'][relative]={'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':sha(p)}
names=['geofusion/lt_soups_math.py','geofusion/lt_soups_train.py','geofusion/lt_soups_sampling.py',
 'geofusion/lt_soups_suite.py','geofusion/lt_soups_predict.py','geofusion/foundation_train.py',
 'geofusion/streetclip_adapt.py','geofusion/streetclip_lora_rerank.py','geofusion/streetclip_rerank.py',
 'geofusion/streetclip_views.py','geofusion/foundation_cache.py','configs/lt_soups_geolocation.json',
 'hpc/run_lt_soups_geolocation_35gb.sbatch']
for name in names:
 p=source/name
 if p.exists():result['source_files'][name]={'sha256':sha(p),'text':p.read_text()}
result['logs']={}
for suffix in ('out','err'):
 p=root/f'logs/lt_soups_geolocation_20261201_171212_237631.{suffix}'
 result['logs'][suffix]=p.read_text(errors='replace')
print(json.dumps(result))
'''


if __name__ == '__main__':
    report, attempts = query(REMOTE)
    report['ssh_attempts'] = attempts
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    folder = ROOT / 'outputs' / ('lt_soups_237631_implementation_audit_' + stamp)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'run_snapshot.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    import hashlib
    matches = {}
    for name, value in report['source_files'].items():
        path = folder / 'remote_source' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value['text'], encoding='utf-8', newline='')
        matches[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value['sha256']
    (folder / 'source_matches.json').write_text(json.dumps(matches, indent=2) + '\n')
    print(json.dumps({'folder': str(folder), 'metadata_files': len(report['files']),
                      'protected_checkpoints': len(report['checkpoints']), 'source_matches': matches}))
