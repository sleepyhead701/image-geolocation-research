"""Read-only audit of assets and past failures before selecting short papers."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hpc"))
from deploy_gated_v2 import remote_python


def main():
    result = remote_python('''
from pathlib import Path
import json,subprocess
from datetime import datetime,timezone
root=Path('/datastore/binhvp/DinhThienPhuc')
result={'checked_at_utc':datetime.now(timezone.utc).isoformat()}
result['queue']=subprocess.check_output(['squeue','-r','-u','binhvp','-h','-o','%i|%j|%T|%R'],text=True)
result['logs']={}
for word in ('plonk','gaea','globe'):
 paths=sorted((root/'logs').glob('*'+word+'*'),key=lambda p:p.stat().st_mtime)[-8:]
 for p in paths:
  if p.is_file() and p.suffix in ('.err','.out'):
   with p.open('rb') as f:f.seek(max(0,p.stat().st_size-5000));data=f.read()
   result['logs'][str(p)]=data.decode('utf-8',errors='replace')
result['assets']={}
for parent in ('models/geobench','models/geopaper_native','models/papers_20261207','third_party'):
 p=root/parent
 if not p.exists():continue
 for d in p.iterdir():
  if d.is_dir() and any(k in d.name.lower() for k in ('plonk','gaea','globe','qwen25','qwen2.5')):
   result['assets'][str(d)]=[{'name':f.name,'bytes':f.stat().st_size} for f in d.iterdir() if f.is_file()]
result['envs']={}
code="import importlib.util,json;print(json.dumps({k:importlib.util.find_spec(k) is not None for k in ['torch','transformers','qwen_vl_utils','peft','accelerate','geoopt','shapely','torchdiffeq','hydra','diffusers','timm','einops','av']}))"
for name in ('geobench_gps','geobench_peft','papers_20261207_modern'):
 py=root/'envs'/name/'bin/python'
 if py.exists():
  r=subprocess.run([str(py),'-c',code],capture_output=True,text=True,timeout=30)
  result['envs'][name]={'rc':r.returncode,'out':r.stdout,'err':r.stderr}
print(json.dumps(result))
''')
    path = ROOT / "outputs/paper_pipeline_survey_20261207/recent_short_candidates.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
