"""Small isolated dependency overlay for native geolocation baselines."""
import fcntl
import json
from pathlib import Path
import subprocess

root=Path('/datastore/binhvp/DinhThienPhuc')
base=root/'envs/foundation_v3/bin/python'
env=root/'envs/geobench_gps'
with (root/'tmp/geobench_gps_environment.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not (env/'bin/python').exists():
        subprocess.run([str(base),'-m','venv',str(env)],check=True)
    py=env/'bin/python'
    paths=json.loads(subprocess.check_output([str(base),'-c',
        'import sys,json;print(json.dumps([p for p in sys.path if p.endswith("site-packages")]))'],text=True))
    site=Path(subprocess.check_output([str(py),'-c',
        'import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip())
    (site/'z_foundation_packages.pth').write_text('\n'.join(paths)+'\n')
    subprocess.run([str(py),'-m','pip','install','--no-deps',
        'shapely==2.1.2','geoopt==0.5.1','torchdiffeq==0.2.5','einops==0.8.1',
        'timm==0.9.16','accelerate==1.11.0','psutil==7.1.0','pandas==2.3.3',
        'python-dateutil==2.9.0.post0','pytz==2025.2','tzdata==2025.2','six==1.17.0'],check=True)
    subprocess.run([str(py),'-c','import shapely,geoopt,torchdiffeq,torch,transformers,pandas,einops,timm;print(torch.__version__)'],check=True)
