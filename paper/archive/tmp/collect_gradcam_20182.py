from pathlib import Path
import json
import shlex
import subprocess
import sys
import tarfile

root = Path('F:/geoguessr')
sys.path.insert(0, str(root/'hpc'))
from deploy_gated_v2 import SSH

remote = '/datastore/binhvp/DinhThienPhuc/runs/streetclip_gradcam_20261113_135500'
archive = root/'tmp/streetclip_gradcam_20182_results.tar.gz'
output = root/'output/analysis/streetclip_gradcam_20261113_135500'
with archive.open('wb') as stream:
    subprocess.run([*SSH, 'tar -czf - -C '+shlex.quote(remote)+' .'],
                   stdout=stream, stderr=subprocess.PIPE, check=True, timeout=180)
output.mkdir(parents=True, exist_ok=True)
with tarfile.open(archive) as tar:
    members = tar.getmembers()
    assert all((m.isfile() or m.isdir()) and (output/m.name).resolve().is_relative_to(output.resolve()) for m in members)
    tar.extractall(output, filter='data')
complete = json.loads((output/'complete.json').read_text())
images = list(output.glob('*/gradcam_vs_occlusion.png'))
assert len(images) == complete['cases']
print(json.dumps({'output': str(output), 'images': len(images), 'archive_bytes': archive.stat().st_size,
                  'complete': complete}, ensure_ascii=False))
