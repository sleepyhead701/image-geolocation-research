"""Install binary dependency overlays and import-check them without using a GPU."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
tasks=[('legacy','geobench_vlm_20261121_143954','legacy_setup.py'),
       ('peft','geobench_vlm_20261121_145455','hpc/setup_geobench_peft.py'),
       ('gps','geobench_gps_20261121_144522','hpc/setup_geobench_gps.py')]
result=h.remote_python(f'''
import json,subprocess,os
from pathlib import Path
root=Path({h.REMOTE_ROOT!r}).resolve();base=root/'envs/foundation_v3/bin/python'
for key in ('TMPDIR','PIP_CACHE_DIR','HF_HOME','MPLCONFIGDIR'):
 assert Path(os.environ[key]).resolve().is_relative_to(root)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')
results=[]
for kind,folder,script in {tasks!r}:
 path=root/'projects'/folder/script;assert path.resolve().is_relative_to(root)
 r=subprocess.run([str(base),str(path)],env=env,capture_output=True,text=True,timeout=180)
 results.append({{'kind':kind,'success':r.returncode==0,'stdout_tail':r.stdout[-1000:],'stderr_tail':r.stderr[-1000:]}})
 if r.returncode:break
print(json.dumps({{'results':results,'GPU_used':False}}))
''',timeout=590)
(root/'artifacts/geobench_overlay_verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
