"""Archive public primary-source metadata without credentials or remote execution."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import requests

OUT=Path(__file__).resolve().parent/'primary_sources'
OUT.mkdir(exist_ok=True)
MODELS={
 'qwen2':'Qwen/Qwen3-VL-2B-Instruct','qwen4':'Qwen/Qwen3-VL-4B-Instruct',
 'qwen8':'Qwen/Qwen3-VL-8B-Instruct',
 'llava_mistral':'llava-hf/llava-v1.6-mistral-7b-hf',
 'llava_vicuna':'llava-hf/llava-v1.6-vicuna-7b-hf',
 'globe':'globe-project/GLOBE-Qwen2.5VL-7B',
 'georeasoner':'ling1996/GeoReasoner_Models',
 'plonk':'nicolas-dufour/PLONK_OSV_5M',
 'internvl1':'OpenGVLab/InternVL2_5-1B',
 'internvl4':'OpenGVLab/InternVL2_5-4B',
 'internvl8':'OpenGVLab/InternVL2_5-8B'}
REPOS={'geoclip':'VicenteVivan/geo-clip','plonk':'nicolas-dufour/plonk',
 'earthvision':'Fahim17/EarthVision26_55','globe':'lingli1996/GLOBE',
 'pigeon':'LukasHaas/PIGEON','georeasoner':'lingli1996/GeoReasoner',
 'georanker':'Applied-Machine-Learning-Lab/GeoRanker'}

def model(item):
 key,repo=item
 r=requests.get('https://huggingface.co/api/models/'+repo,timeout=60);r.raise_for_status()
 meta=r.json();sha=meta['sha']
 result={'repo':repo,'revision':sha,'gated':meta.get('gated'),
         'siblings':[x['rfilename'] for x in meta.get('siblings',[])]}
 for file in ('config.json','processor_config.json','preprocessor_config.json','README.md'):
  q=requests.get(f'https://huggingface.co/{repo}/resolve/{sha}/{file}',timeout=60)
  if q.status_code==200:
   (OUT/f'{key}_{file}').write_bytes(q.content)
   if file=='config.json':result['config']=q.json()
 (OUT/f'{key}_metadata.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 return key,{'repo':repo,'revision':sha,'gated':result['gated'],
             'architecture':result.get('config',{}).get('architectures')}

def repository(item):
 key,repo=item
 r=requests.get(f'https://api.github.com/repos/{repo}/commits/HEAD',timeout=60);r.raise_for_status()
 sha=r.json()['sha']
 r=requests.get(f'https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1',timeout=60);r.raise_for_status()
 tree=r.json()
 result={'repo':repo,'revision':sha,'tree':tree}
 (OUT/f'{key}_repository.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 paths=[x['path'] for x in tree['tree'] if x['type']=='blob' and (
     x['path'].endswith('README.md') or (key=='geoclip' and x['path'].endswith('.py'))
     or (key=='plonk' and ('pipeline' in x['path'] or x['path'].endswith('pyproject.toml'))))]
 for path in paths:
  q=requests.get(f'https://raw.githubusercontent.com/{repo}/{sha}/{path}',timeout=60);q.raise_for_status()
  (OUT/(key+'_'+path.replace('/','__'))).write_bytes(q.content)
 return key,{'repo':repo,'revision':sha,'archived_files':paths}

if __name__=='__main__':
 jobs=[(model,x) for x in MODELS.items()]+[(repository,x) for x in REPOS.items()]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(fun,item) for fun,item in jobs]
  for f in concurrent.futures.as_completed(futures):
   try:print(json.dumps(f.result()),flush=True)
   except Exception as e:print(type(e).__name__+': '+str(e),flush=True)
