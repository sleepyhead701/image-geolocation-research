import json,subprocess
from pathlib import Path
root=Path('/datastore/binhvp/DinhThienPhuc')
base=root/'envs/foundation_v3/bin/python';env=root/'envs/geobench_peft'
if not (env/'bin/python').exists():subprocess.run([str(base),'-m','venv',str(env)],check=True)
py=env/'bin/python'
paths=json.loads(subprocess.check_output([str(base),'-c',
    'import sys,json;print(json.dumps([p for p in sys.path if p.endswith("site-packages")]))'],text=True))
site=Path(subprocess.check_output([str(py),'-c',
    'import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip())
(site/'z_foundation_packages.pth').write_text('\n'.join(paths)+'\n')
subprocess.run([str(py),'-m','pip','install','--no-deps','peft==0.17.1',
    'accelerate==1.11.0','psutil==7.1.0','sentencepiece==0.2.1','einops==0.8.1'],check=True)
subprocess.run([str(py),'-c','import peft,accelerate,torch,transformers;print(peft.__version__)'],check=True)
