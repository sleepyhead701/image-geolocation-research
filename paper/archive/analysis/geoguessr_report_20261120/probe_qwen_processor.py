"""Audit actual processor resolution on validation only; never change its settings."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
receipt=json.loads((root/'artifacts/geobench_vlm_deployment.json').read_text())
code=f'''
import json,torch
from pathlib import Path
from transformers import AutoProcessor
from geofusion.geobench_train import verify_split
from geofusion.foundation_cache import RawImages
from geobaseline.preprocessing import mask_interface
from geofusion.geobench_vlm import PROMPT,configure_native_processor,verify_pixel_budget
torch.set_num_threads(2)
root=Path({h.REMOTE_ROOT!r});source=Path({receipt['source']!r})
labels,rows,_,_=verify_split(source/'artifacts/streetclip_visual_split_20261110')
row=next(r for r in rows if r['split']=='val')
image=mask_interface(RawImages(root/'data/compressed_dataset',[row])[0][0])
processor=AutoProcessor.from_pretrained(root/'models/geobench/qwen2_89644892e4d8',
 local_files_only=True,trust_remote_code=False,max_pixels=802816)
prompt=PROMPT.format(labels=json.dumps(labels,ensure_ascii=False))
text=processor.apply_chat_template([{{'role':'user','content':[{{'type':'image','image':image}},
    {{'type':'text','text':prompt}}]}}],tokenize=False,add_generation_prompt=True)
inputs=processor(text=[text],images=[image],return_tensors='pt')
config=processor.image_processor.to_dict()
before_grid=inputs['image_grid_thw'].tolist()
configure_native_processor(processor,'qwen2',802816)
fixed=processor(text=[text],images=[image],return_tensors='pt')
verify_pixel_budget(fixed,processor,'qwen2',802816)
patch=processor.image_processor.patch_size
pixels=fixed['image_grid_thw'][0,1:].prod().item()*patch*patch
assert pixels<=802816
print(json.dumps({{'validation_relative_path':row['relative_path'],'image_width_height':list(image.size),
 'processor':type(processor.image_processor).__name__,'size':config.get('size'),
 'min_pixels':config.get('min_pixels'),'max_pixels':config.get('max_pixels'),
 'image_grid_thw':inputs.get('image_grid_thw').tolist(),'prompt_tokens':inputs['input_ids'].shape[1],
 'all_input_shapes':{{k:list(v.shape) for k,v in inputs.items()}},
 'verified_size_override':{{'before_grid':before_grid,'after_grid':fixed['image_grid_thw'].tolist(),
    'resized_pixels':pixels,'patch_size':patch,'cap_enforced':True}},
 'policy':'CPU preprocessing check of one validation image only; no running worker altered by this probe'}}))
'''
result=h.remote_python(f'''
import subprocess,json
from pathlib import Path
root=Path({h.REMOTE_ROOT!r})
result=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-c',{code!r}],
 cwd=Path({receipt['source']!r}),capture_output=True,text=True,check=True)
print(result.stdout.strip().splitlines()[-1])
''',timeout=120)
(Path(__file__).parent/'qwen_processor_audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
