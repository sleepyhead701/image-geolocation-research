"""Read-only protocol audit: inspect released assets and existing predictions.

No sbatch/srun, no model weights loaded, no image inference or retraining.
"""
import json
from pathlib import Path
import sys
import requests

root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
folder=root/'analysis/benchmark_fairness_20261123';folder.mkdir(exist_ok=True)
session=requests.Session()
metadata=session.get('https://api.github.com/repos/Fahim17/EarthVision26_55',timeout=45)
metadata.raise_for_status();metadata=metadata.json()
branch=metadata['default_branch']
tree=session.get('https://api.github.com/repos/Fahim17/EarthVision26_55/git/trees/'+branch,
    params={'recursive':'1'},timeout=45);tree.raise_for_status();tree=tree.json()
files=[item['path'] for item in tree['tree'] if item['type']=='blob']
repo={'url':'https://github.com/Fahim17/EarthVision26_55','sha':tree['sha'],
    'default_branch':branch,'files':files,
    'inference_or_environment_files':[name for name in files if name.endswith(('.py','.ipynb','.sh','.yaml','.yml','.toml'))
        or Path(name).name.startswith(('requirements','Dockerfile'))]}
(folder/'paper_repository_inventory.json').write_text(json.dumps(repo,indent=2),encoding='utf8')
receipt=json.loads((root/'artifacts/geobench_vlm_deployment.json').read_text())
selected=[job for job in receipt['jobs'] if job['model'] in ('qwen4','qwen8','llava_mistral')]
code=f'''
import csv,json,hashlib
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from transformers import AutoTokenizer,AutoProcessor
from geobaseline.io import load_json,load_prepared,file_sha256
from geobaseline.preprocessing import mask_interface
from geofusion.foundation_cache import RawImages
root=Path({h.REMOTE_ROOT!r});jobs={selected!r};items=[]
labels,manifest,_,_=load_prepared(Path({receipt['source']!r})/'artifacts/streetclip_visual_split_20261110')
validation_row=next(row for row in manifest if row['split']=='val')
validation_image=mask_interface(RawImages(root/'data/compressed_dataset',[validation_row])[0][0])
for job in jobs:
 directory=Path(job['output']);plan=load_json(directory/'plan.json');key=job['model']
 model=root/'models/geobench'/(key+'_'+plan['model']['revision'][:12])
 if key=='qwen4':model=root/'models/qwen3_vl_4b_ebb281ec70b0'
 tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
 with (directory/'predictions.jsonl').open() as f:predictions=[json.loads(line) for line in f]
 assert len(predictions)==7504
 tokenized=tokenizer([r['output'] for r in predictions],add_special_tokens=False,return_length=True,
    padding=False,truncation=False,verbose=False)
 lengths=np.asarray(tokenized['length']);diag=load_json(directory/'metrics.json')
 sensitivity=load_json(directory/'paper_normalization_sensitivity.json')
 loading=load_json(directory/'model_loading_info.json')
 distribution=Counter(labels[r['top_ids'][0]] if r['top_ids'][0]>=0 else '<invalid>' for r in predictions)
 # Construct only CPU image preprocessing, on one validation image. This does
 # not execute a model forward or read test images to choose settings.
 processor=AutoProcessor.from_pretrained(model,local_files_only=True,trust_remote_code=False)
 native_image=processor.image_processor.to_dict()
 native_inputs=processor.image_processor(images=[validation_image],return_tensors='pt')
 observed=load_json(directory/'processor_configuration.json')
 dimensions={{k:list(v.shape) for k,v in native_inputs.items() if hasattr(v,'shape')}}
 native_grid=native_inputs.get('image_grid_thw')
 sample={{'split':'val','relative_path':validation_row['relative_path'],
  'original_width_height':list(validation_image.size),'native_input_shapes':dimensions,
  'native_image_grid_thw':native_grid.tolist() if native_grid is not None else None}}
 if native_grid is not None:
  patch=processor.image_processor.patch_size
  sample['native_resized_pixels']=int(native_grid[0,1:].prod())*patch*patch
  sample['native_exceeds_run_pixel_cap']=sample['native_resized_pixels']>plan['max_pixels']
 with (directory/'per_class.csv').open(newline='') as f:per_class=list(csv.DictReader(f))
 field_names=('top1_accuracy','top5_accuracy','macro_f1_supported')
 primary_secondary_equal=all(abs(diag[k]-sensitivity[k])<1e-12 for k in field_names)
 primary_secondary_equal &= all(abs(diag['cohorts_by_unique_image_count'][g]['macro_f1_supported']-
  sensitivity['cohorts_by_unique_image_count'][g]['macro_f1_supported'])<1e-12 for g in ('1-19','20-99'))
 config=load_json(model/'config.json');generation=load_json(model/'generation_config.json')
 item={{'model':key,'repo':plan['model']['repo'],'revision':plan['model']['revision'],
  'plan':plan,'actual_model_loading':loading,'released_dtype':config.get('torch_dtype',config.get('dtype')),
  'native_image_processor':native_image,'observed_processor_configuration':observed,
  'native_generation_configuration':generation,
  'token_lengths_retokenized':{{'min':int(lengths.min()),'median':float(np.median(lengths)),
    'p99':float(np.quantile(lengths,.99)),'max':int(lengths.max()),
    'at_least_125_tokens':int((lengths>=125).sum()),
    'limitation':'Decoded text retokenization is not proof of EOS; generated token IDs were not saved'}},
  'invalid_schema':diag['invalid_schema_samples'],'invalid_top1':diag['invalid_top1_samples'],
  'paper_parser_all_five_scores_unchanged':bool(primary_secondary_equal),
  'unique_top1_predictions':len(distribution),'top1_prediction_counts':distribution.most_common(8),
  'bad_schema_outputs':[r['output'] for r in predictions if r['diagnostic']['invalid_schema']][:3],
  'native_processor_validation_probe':sample,
  'predictions_sha256':file_sha256(directory/'predictions.jsonl')}}
 if key=='llava_mistral':
  text=processor.apply_chat_template([{{'role':'user','content':[{{'type':'image'}},
    {{'type':'text','text':plan['prompt']}}]}}],tokenize=False,add_generation_prompt=True)
  item['chat_template_prefix_suffix']={{'prefix':text[:50],'suffix':text[-55:],
    'uses_inst_template':text.startswith('[INST]') or text.startswith('<s>[INST]'),
    'has_image_token':'<image>' in text}}
 items.append(item)
print(json.dumps({{'as_of_utc':datetime.now(timezone.utc).isoformat(),'models':items,
 'new_slurm_jobs_submitted':0,'gpu_inference_calls':0,'model_weight_loads':0,
 'validation_images_preprocessed':1,'test_predictions_reused':7504}}))
'''
result=h.remote_python(f'''
import json,subprocess,os
from pathlib import Path
root=Path({h.REMOTE_ROOT!r})
environment=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-c',{code!r}],
 cwd=Path({receipt['source']!r}),env=environment,capture_output=True,text=True,check=True)
print(r.stdout.strip().splitlines()[-1])
''',timeout=180)
(folder/'actual_run_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
compact={'repository':repo,'models':[{key:item[key] for key in ('model','released_dtype',
    'token_lengths_retokenized','invalid_schema','invalid_top1','paper_parser_all_five_scores_unchanged',
    'unique_top1_predictions','top1_prediction_counts','native_processor_validation_probe')}
    for item in result['models']],'new_slurm_jobs_submitted':0,'gpu_inference_calls':0}
(folder/'audit_summary.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(compact,ensure_ascii=False,indent=2))
