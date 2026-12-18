"""Fetch and hash the immutable *pretrained* rectangular embedding cache."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hpc'))
from deploy_gated_v2 import remote_python
from geobaseline.io import file_sha256

REMOTE=r'''
from pathlib import Path
import hashlib,json
root=Path('/datastore/binhvp/DinhThienPhuc')
cache=root/'runs/streetclip_extensions_20261112_141508/resolution672/features'
meta=json.loads((cache/'complete.json').read_text())
assert meta['spec']['manifest_sha256']=='ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
assert meta['spec']['view']['canvas_width_height']==[672,294]
assert meta['spec']['weights']['spec']['revision']=='e3561ba2ad9bf14c9efd6b0092607b8497efbfea'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files={name:sha(cache/name) for name in ('features.npy','paths.json','complete.json')}
print(json.dumps({'cache':str(cache),'sha256':files,'metadata':meta}))
'''


if __name__=='__main__':
    proof=remote_python(REMOTE)
    directory=ROOT/'research/lt_soups_inputs_20261201'
    directory.mkdir(parents=True,exist_ok=True)
    for name,digest in proof['sha256'].items():
        path=directory/name
        if not path.exists():
            subprocess.run(['scp','-F',str(ROOT/'hpc/ssh_config'),'-o','BatchMode=yes',
                'uit-hpc:'+proof['cache']+'/'+name,str(path)],check=True)
        assert file_sha256(path)==digest,name
    (directory/'verified_inputs.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'directory':str(directory),'sha256':proof['sha256']}))
