"""Upload the visual split and submit independent XAI and E1/E2/E3 jobs."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


CODE = ('geofusion/foundation_cache.py', 'geofusion/foundation_train.py', 'geofusion/prototype_suite.py',
        'geofusion/prototype_xai.py', 'geofusion/streetclip_ablation.py', 'geofusion/streetclip_views.py',
        'geofusion/streetclip_geometry.py', 'geofusion/streetclip_rerank.py', 'hpc/run_streetclip_followup_35gb.sbatch')
PREPARED = ('manifest.csv', 'labels.json', 'class_support.csv', 'summary.json', 'duplicates.csv', 'image_errors.csv')


def relocate_output(path):
    old_root = '/datastore/binhvp/phucdt'
    if path.startswith(old_root + '/'):
        path = REMOTE_ROOT + path[len(old_root):]
    if not path.startswith(REMOTE_ROOT + '/runs/'):
        raise ValueError('Prior run is outside the authorized directory')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--stamp', default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--geometry-after', type=Path, help='Prior follow-up deployment JSON')
    mode.add_argument('--rerank-from', type=Path, help='Follow-up deployment with trained reference heads')
    mode.add_argument('--rectangular-rerank-from', type=Path, help='Completed rectangular geometry deployment')
    parser.add_argument('--reuse-crops-from', type=Path, help='Completed four-crop reranking deployment')
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}', args.stamp):
        raise ValueError('Use stamp YYYYMMDD_HHMMSS')
    prior = None
    previous = args.geometry_after or args.rerank_from or args.rectangular_rerank_from
    suffix = 'followup'
    if args.geometry_after:
        suffix = 'geometry'
    elif args.rerank_from:
        suffix = 'rerank'
    elif args.rectangular_rerank_from:
        suffix = 'rerank_rectangular'
    if previous:
        key = 'geometry' if args.rectangular_rerank_from else 'ablation'
        prior = dict(json.loads(previous.read_text(encoding='utf-8'))['jobs'][key])
        if not re.fullmatch(r'\d+', prior['job_id']):
            raise ValueError('Invalid ablation job ID')
        prior['output'] = relocate_output(prior['output'])
    crop_run = None
    if args.rectangular_rerank_from:
        if not args.reuse_crops_from:
            parser.error('--rectangular-rerank-from requires --reuse-crops-from')
        crop_run = relocate_output(json.loads(args.reuse_crops_from.read_text(encoding='utf-8'))['jobs']['rerank']['output'])
    elif args.reuse_crops_from:
        parser.error('--reuse-crops-from requires --rectangular-rerank-from')
    name = f'streetclip_{suffix}_{args.stamp}'
    paths = {key: ROOT / key for key in CODE} | {
        'artifacts/visual_split/' + key: args.prepared / key for key in PREPARED}
    expected = {key: digest(path) for key, path in paths.items()}
    staging = ROOT / 'tmp' / name
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging / 'overlay.tar.gz'
    if archive.exists():
        with tarfile.open(archive) as tar:
            if {key: hashlib.sha256(tar.extractfile(key).read()).hexdigest() for key in paths} != expected:
                raise ValueError('Source changed. Use a new stamp.')
    else:
        temporary = archive.with_suffix('.tmp')
        with tarfile.open(temporary, 'w:gz') as tar:
            for key, path in paths.items():
                tar.add(path, arcname=key, recursive=False)
        temporary.replace(archive)
    uploaded = upload(archive, f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    prior_run = prior['output'] if prior else None
    prior_job = prior['job_id'] if prior else None
    result = remote_python(f'''
from pathlib import Path
import fcntl,hashlib,json,shutil,subprocess,tarfile,tempfile
root=Path({REMOTE_ROOT!r}).resolve()
name={name!r}
original=root/'projects/geoguessr_foundation_v3_20261106_112149'
source=root/'projects'/('geoguessr_'+name)
output=root/'runs'/name
archive=Path({uploaded['path']!r})
assert all(p.resolve().is_relative_to(root) for p in (original,source,output,archive))
expected={expected!r}
prior_run={prior_run!r}
prior_job={prior_job!r}
crop_run={crop_run!r}
mode={suffix!r}
def digest(p):
 with p.open('rb') as f:
  return hashlib.file_digest(f,'sha256').hexdigest()
record=root/'logs'/(name+'.submission.json')
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if not source.exists():
  stage=Path(tempfile.mkdtemp(prefix=name+'.stage.',dir=source.parent))
  inventory=json.loads((original/'snapshot_sha256.json').read_text())
  for rel,sha in inventory.items():
   if rel in expected or rel.split('/')[0] not in ('geobaseline','geofusion','artifacts'):
    continue
   src,dst=original/rel,stage/rel
   assert src.resolve().is_relative_to(original) and dst.resolve().is_relative_to(stage)
   assert digest(src)==sha,rel
   dst.parent.mkdir(parents=True,exist_ok=True)
   shutil.copyfile(src,dst)
  with tarfile.open(archive) as tar:
   members=tar.getmembers()
   assert set(m.name for m in members)==set(expected)
   assert all(m.isfile() and (stage/m.name).resolve().is_relative_to(stage) for m in members)
   tar.extractall(stage,filter='data')
  for rel,sha in expected.items():
   assert digest(stage/rel)==sha,rel
  stage.rename(source)
 for rel,sha in expected.items():
  assert digest(source/rel)==sha,rel
 batch=source/'hpc/run_streetclip_followup_35gb.sbatch'
 subprocess.run(['bash','-n',str(batch)],check=True)
 python=root/'envs/foundation_v3/bin/python'
 subprocess.run([str(python),'-m','geofusion.streetclip_ablation','--help'],cwd=source,stdout=subprocess.DEVNULL,check=True)
 subprocess.run([str(python),'-c',
  'from geobaseline.io import load_prepared; load_prepared("artifacts/visual_split");'
  'import torch;from transformers import CLIPVisionConfig,CLIPVisionModelWithProjection;torch.set_num_threads(1);'
  'c=CLIPVisionConfig(image_size=336,patch_size=14,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,projection_dim=16);'
  'm=CLIPVisionModelWithProjection(c).eval();'
  'assert m(torch.zeros(1,3,504,504),interpolate_pos_encoding=True).image_embeds.shape==(1,16);'
  'from PIL import Image;from transformers import CLIPImageProcessor;'
  'from geofusion.streetclip_geometry import encode_rectangle;'
  'im=[Image.new("RGB",(1536,662))]; p=CLIPImageProcessor(); cpu=torch.device("cpu");'
  'assert encode_rectangle("streetclip",im,m,p,cpu).shape==(1,16);'
  'from geofusion.streetclip_rerank import encode_crops,rerank;'
  'assert encode_crops("streetclip",im,m,p,cpu).shape==(1,64);'
  'g=torch.tensor([[5.,4.,3.,2.,1.,0.]]); l=torch.tensor([[0.,0.,0.,0.,8.,100.]]);'
  'assert rerank(g,l,1.)[0].tolist()==[[4,0,1,2,3]]'],cwd=source,check=True)
 values=json.loads(record.read_text()) if record.exists() else {{}}
 stages={{'geometry':[('geometry','03:00:00')], 'rerank':[('rerank','04:00:00')],
         'rerank_rectangular':[('rerank_rectangular','02:00:00')],
         'followup':[('xai','00:20:00'),('ablation','05:00:00')]}}[mode]
 for stage,time_limit in stages:
  if stage not in values:
   assert not (output/stage).exists()
   env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_SUITE_DIR={{output}},GEO_STAGE={{stage}}'
   options=[]
   if stage=='geometry':
    ablation=Path(prior_run).resolve()
    assert ablation.is_relative_to(root/'runs') and ablation.name=='ablation'
    env+=f',GEO_PRIOR_ABLATION={{ablation}}'
    if not (ablation/'complete.json').is_file():
     options=['--dependency=afterok:'+prior_job,'--kill-on-invalid-dep=yes']
   if stage in ('rerank','rerank_rectangular'):
    is_rect=stage=='rerank_rectangular'
    reference=(Path(prior_run)/('rectangular_la' if is_rect else 'reference_la')).resolve()
    assert reference.is_relative_to(root/'runs')
    for seed in (406,407,408):
     directory=reference/f'seed_{{seed}}'
     checkpoint=json.loads((directory/'training_complete.json').read_text())
     assert checkpoint['manifest_sha256']==expected['artifacts/visual_split/manifest.csv']
     assert digest(directory/'best.pt')==checkpoint['checkpoint_sha256']
    subprocess.run([str(python),'-m','geofusion.streetclip_rerank','--help'],cwd=source,
                   stdout=subprocess.DEVNULL,check=True)
    env+=f',GEO_RERANK_REFERENCE={{reference}}'
    if is_rect:
     global_cache=Path(prior_run)/'features/rectangular'
     crop_cache=Path(crop_run)/'features/e2_crops'
     assert all(p.resolve().is_relative_to(root/'runs') for p in (global_cache,crop_cache))
     for cache in (global_cache,crop_cache):
      meta=json.loads((cache/'complete.json').read_text())
      assert meta['images']==49996 and meta['spec']['manifest_sha256']==expected['artifacts/visual_split/manifest.csv']
      for rel,sha in meta['sha256'].items(): assert digest(cache/rel)==sha,rel
     env+=f',GEO_RERANK_GLOBAL_CACHE={{global_cache}},GEO_RERANK_CROP_CACHE={{crop_cache}}'
   log=f'{{root}}/logs/{{name}}_{{stage}}_%j'
   r=subprocess.run(['sbatch','--parsable','--time='+time_limit,'--job-name=phucdt_clip_'+stage,
                     '--chdir='+str(root),'--output='+log+'.out','--error='+log+'.err','--export',env,*options,str(batch)],
                    capture_output=True,text=True,check=True)
   job=r.stdout.strip().split(';')[0]
   assert job.isdigit(),r.stdout
   values[stage]={{'job_id':job,'output':str(output/stage),'log':log.replace('%j',job)+'.out'}}
   temp=record.with_suffix('.tmp')
   temp.write_text(json.dumps(values,indent=2)+'\\n')
   temp.replace(record)
 for value in values.values():
  q=subprocess.run(['squeue','-h','-j',value['job_id'],'-o','%i|%T|%R'],capture_output=True,text=True)
  value['queue']=q.stdout.strip()
 print(json.dumps({{'source':str(source),'jobs':values,'visual_manifest_sha256':expected['artifacts/visual_split/manifest.csv']}}))
''', timeout=130)
    record_name = f'streetclip_{suffix}_deployment.json'
    (ROOT / 'artifacts' / record_name).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
