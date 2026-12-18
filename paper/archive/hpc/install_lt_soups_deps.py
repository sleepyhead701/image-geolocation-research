"""Install only LT-Soups CPU dependencies into an isolated sidecar directory."""
import json
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,upload,remote_python


if __name__=='__main__':
    folder=ROOT/'research/lt_soups_linux_wheels'
    wheels=sorted(folder.glob('*.whl'))
    assert len(wheels)==4,'Download the four pinned Linux wheels first'
    expected={p.name:digest(p) for p in wheels}
    archive=folder/'dependencies.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for wheel in wheels:tar.add(wheel,arcname=wheel.name,recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/lt_soups_dependencies_{digest(archive)[:12]}.tar.gz')
    version_code="import numpy,torch,scipy,joblib,threadpoolctl,sklearn,json; print(json.dumps(dict(numpy=numpy.__version__,torch=str(torch.__version__),scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__,threadpoolctl=threadpoolctl.__version__)))"
    baseline_code="import numpy,torch,scipy,json; print(json.dumps(dict(numpy=numpy.__version__,torch=str(torch.__version__),scipy=scipy.__version__,numpy_path=numpy.__file__,torch_path=torch.__file__,scipy_path=scipy.__file__)))"
    result=remote_python(f'''
from pathlib import Path
import hashlib,json,os,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
target=root/'envs/lt_soups_deps_20261201'
wheel_dir=root/'tmp/lt_soups_linux_wheels_20261201'
assert target.resolve().is_relative_to(root) and wheel_dir.resolve().is_relative_to(root)
python=root/'envs/foundation_v3/bin/python'
def call(args,env=None):
 p=subprocess.run(args,capture_output=True,text=True,env=env)
 assert p.returncode==0,p.stdout+p.stderr
 return p.stdout.strip()
before=json.loads(call([str(python),'-c',{baseline_code!r}]))
wheel_dir.mkdir(exist_ok=True)
expected={expected!r}
with tarfile.open({uploaded['path']!r}) as tar:
 assert {{m.name for m in tar.getmembers()}}==set(expected)
 assert all(m.isfile() and (wheel_dir/m.name).resolve().is_relative_to(wheel_dir) for m in tar.getmembers())
 tar.extractall(wheel_dir,filter='data')
for name,checksum in expected.items():
 with (wheel_dir/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==checksum
if not (target/'complete.json').exists():
 target.mkdir(exist_ok=True)
 install=call([str(python),'-m','pip','install','--no-index','--no-deps','--no-cache-dir',
    '--target',str(target),*[str(wheel_dir/name) for name in expected]])
env=dict(os.environ,PYTHONPATH=str(target))
versions=json.loads(call([str(python),'-c',{version_code!r}],env))
assert versions['sklearn']=='1.8.0' and versions['scipy']=='1.16.3'
assert versions['joblib']=='1.5.2' and versions['threadpoolctl']=='3.6.0'
after=json.loads(call([str(python),'-c',{baseline_code!r}]))
assert before==after,'The baseline Python environment changed'
result={{'path':str(target),'versions':versions,'wheel_sha256':expected,
 'baseline_environment_unchanged':True,'baseline':before}}
(target/'complete.json').write_text(json.dumps(result,indent=2)+chr(10))
print(json.dumps(result))
''',timeout=360)
    receipt=ROOT/'artifacts/lt_soups_hpc_dependencies_20261201.json'
    receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'receipt':str(receipt),**result}))
