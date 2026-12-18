"""Pinned native-HF VLMs on the identical masked 7,504-image GeoGuessr test."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

import torch
from geobaseline.io import file_sha256,load_json,save_csv
from geobaseline.preprocessing import mask_interface
from geofusion.cache import canonical_hash
from geofusion.foundation_cache import RawImages
from geofusion.geobench_metrics import parse_countries,ranked_metrics
from geofusion.geobench_train import verify_split,MANIFEST
from geofusion.residual_cache import atomic_json

PROMPT='''Determine the country or territory where this street scene was captured.
Choose only from the following 124 labels, copying their spelling exactly:
{labels}
Return exactly five distinct labels, ordered from most to least likely.
Respond with ONLY a JSON object in this format:
{{"predictions":["Country1","Country2","Country3","Country4","Country5"]}}
Do not include an explanation or any other text.'''


def prefetch(spec,destination):
    from huggingface_hub import snapshot_download
    if spec.get('base_model'):
        prefetch(spec['base_model'],destination.parent/('base_'+spec['base_model']['revision'][:12]))
    destination.mkdir(parents=True,exist_ok=True)
    marker=destination/'verified_download.json'
    if marker.exists():
        old=load_json(marker)
        if old['model']!=spec:
            raise ValueError('Pinned download specification changed')
        for name,sha in old['sha256'].items():
            if file_sha256(destination/name)!=sha:
                raise ValueError('Cached pretrained asset changed: '+name)
        return
    patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt','tokenizer*','vocab*','merges*']
    reviewed=spec.get('reviewed_source_sha256',{})
    patterns+=list(reviewed)
    snapshot_download(spec['repo'],revision=spec['revision'],local_dir=destination,
        token=False,max_workers=3,allow_patterns=['*.json','*.safetensors','*.model',
            '*.jinja','*.txt','tokenizer*','vocab*','merges*']+list(reviewed),
        ignore_patterns=['original/*','onnx/*','*.bin'])
    for name,sha in reviewed.items():
        if file_sha256(destination/name)!=sha:
            raise ValueError('Model implementation differs from inspected pinned source')
    files={p.relative_to(destination).as_posix():file_sha256(p)
           for p in destination.rglob('*') if p.is_file() and '.cache' not in p.parts}
    if not any(name.endswith('.safetensors') for name in files):
        raise ValueError('No safe native model weights were downloaded')
    atomic_json(marker,{'model':spec,'sha256':files})


def read_journal(path,records,fingerprint):
    found={}
    if not path.exists():return found
    data=path.read_bytes();lines=data.splitlines(keepends=True);offset=0
    for index,line in enumerate(lines):
        if not line.endswith(b'\n'):
            # A crash may leave syntactically valid JSON without its commit
            # newline. Discard it too, otherwise the next append joins records.
            if index!=len(lines)-1:raise ValueError('Unterminated non-final journal line')
            with path.open('r+b') as f:
                f.truncate(offset);f.flush();os.fsync(f.fileno())
            break
        try:r=json.loads(line)
        except ValueError:
            if index!=len(lines)-1 or line.endswith(b'\n'):
                raise ValueError('Corrupt committed journal line')
            with path.open('r+b') as f:f.truncate(offset)
            break
        i=r['index']
        if (i in found or i<0 or i>=len(records) or r['fingerprint']!=fingerprint
                or r['relative_path']!=records[i]['relative_path']
                or r['image_sha256']!=records[i]['sha256']):
            raise ValueError('Prediction journal belongs to another benchmark')
        found[i]=r;offset+=len(line)
    return found


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('download','evaluate'))
    for name in ('spec','model-dir','prepared','data-root','output'):
        p.add_argument('--'+name,type=Path,required=name in ('spec','model-dir'))
    p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args();spec=load_json(a.spec)
    if a.stage=='download':prefetch(spec,a.model_dir);return
    if not all((a.prepared,a.data_root,a.output)) or not torch.cuda.is_available():
        raise RuntimeError('Evaluation requires prepared data, output and Slurm GPU')
    labels,rows,support,dataset=verify_split(a.prepared)
    records=([r for r in rows if r['split']=='val'][:2] if a.preflight_only
             else [r for r in rows if r['split']=='test'])
    prompt=PROMPT.format(labels=json.dumps(labels,ensure_ascii=False))
    plan={'model':spec,'manifest_sha256':MANIFEST,'samples':len(records),'preflight_only':a.preflight_only,
        'ui_mask':True,'prompt':prompt,'greedy_decoding':True,'max_pixels':802816,
        'max_new_tokens':spec.get('max_new_tokens',128),
        'dtype':'bfloat16' if spec.get('backend')=='internvl' else 'float16',
        'dynamic_tiles':12 if spec.get('backend')=='internvl' else None,
        'legacy_source_sha256':file_sha256(Path(__file__).with_name('geobench_legacy.py')) if spec.get('backend')=='internvl' else None,
        'normalization':'primary preserves invalid rank slots; secondary EarthVision filtering',
        'source_sha256':file_sha256(__file__),
        'metrics_sha256':file_sha256(Path(__file__).with_name('geobench_metrics.py'))}
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'plan.json').exists() and load_json(a.output/'plan.json')!=plan:
        raise ValueError('Resume plan changed')
    atomic_json(a.output/'plan.json',plan)
    if (a.output/'complete.json').exists():return
    prefetch(spec,a.model_dir)  # verifies cached assets; no implicit new revisions
    torch.set_num_threads(2)
    if spec.get('backend')=='internvl':
        from .geobench_legacy import InternVLRunner
        legacy=InternVLRunner(a.model_dir)
        model=processor=None
    else:
        from transformers import AutoModelForImageTextToText,AutoProcessor
        native_dir=(a.model_dir.parent/('base_'+spec['base_model']['revision'][:12])
                    if spec.get('base_model') else a.model_dir)
        processor=AutoProcessor.from_pretrained(native_dir,local_files_only=True,
            trust_remote_code=False,max_pixels=plan['max_pixels'])
        model=AutoModelForImageTextToText.from_pretrained(native_dir,
            local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16,
            attn_implementation='sdpa').eval().requires_grad_(False).to('cuda')
        if spec.get('backend')=='peft':
            from peft import PeftModel,get_peft_model_state_dict
            from safetensors.torch import load_file
            model=PeftModel.from_pretrained(model,a.model_dir,local_files_only=True,
                is_trainable=False,autocast_adapter_dtype=False).eval()
            stored=load_file(str(a.model_dir/'adapter_model.safetensors'))
            restored=get_peft_model_state_dict(model)
            if set(stored)!=set(restored):raise ValueError('Not all released adapter tensors were loaded')
            for key,value in stored.items():
                if not torch.equal(value.to(dtype=restored[key].dtype),restored[key].cpu()):
                    raise ValueError('Released adapter tensor did not load exactly: '+key)
    fingerprint=canonical_hash(plan)
    journal=a.output/'predictions.jsonl'
    found=read_journal(journal,records,fingerprint)
    raw=RawImages(a.data_root,records)
    began=time.monotonic()
    print(json.dumps({'stage':'start','model':spec['key'],'completed':len(found),
        'total':len(records),'gpu':torch.cuda.get_device_name()}),flush=True)
    with journal.open('ab',buffering=0) as stream:
        for i,row in enumerate(records):
            if i in found:continue
            image=mask_interface(raw[i][0])
            if spec.get('backend')=='internvl':
                answer=legacy(image,prompt,plan['max_new_tokens'])
            else:
                messages=[{'role':'user','content':[{'type':'image','image':image},
                           {'type':'text','text':prompt}]}]
                text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                inputs=processor(text=[text],images=[image],return_tensors='pt').to('cuda')
                # Floating pixels match weight precision; token IDs remain integers.
                inputs={k:v.to(dtype=torch.float16) if v.is_floating_point() else v
                        for k,v in inputs.items()}
                with torch.inference_mode():
                    output=model.generate(**inputs,do_sample=False,
                        max_new_tokens=plan['max_new_tokens'],use_cache=True)
                answer=processor.batch_decode(output[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0]
            ids,diagnostic=parse_countries(answer,labels)
            filtered,_=parse_countries(answer,labels,filter_invalid=True)
            entry={'index':i,'relative_path':row['relative_path'],'image_sha256':row['sha256'],
                'fingerprint':fingerprint,'output':answer,'top_ids':ids,
                'paper_filtered_top_ids':filtered,'diagnostic':diagnostic}
            stream.write((json.dumps(entry,ensure_ascii=False)+'\n').encode('utf8'))
            os.fsync(stream.fileno());found[i]=entry
            if len(found)%100==0 or len(found)==len(records):
                print(json.dumps({'stage':'predict','model':spec['key'],'completed':len(found),
                    'total':len(records),'session_seconds':time.monotonic()-began}),flush=True)
    if set(found)!=set(range(len(records))):raise ValueError('Incomplete test predictions')
    targets=[int(r['label_id']) for r in records]
    metrics,pc=ranked_metrics(targets,[found[i]['top_ids'] for i in range(len(records))],labels,support)
    sensitivity,_=ranked_metrics(targets,[found[i]['paper_filtered_top_ids'] for i in range(len(records))],labels,support)
    metrics.update(model=spec,manifest_sha256=MANIFEST,
        invalid_schema_samples=sum(r['diagnostic']['invalid_schema'] for r in found.values()),
        invalid_country_names=sum(r['diagnostic']['invalid_names'] for r in found.values()),
        duplicate_names=sum(r['diagnostic']['duplicates'] for r in found.values()),
        zero_shot=True,complete=True,predictions_sha256=file_sha256(journal))
    save_csv(a.output/'per_class.csv',pc,list(pc[0]))
    atomic_json(a.output/'metrics.json',metrics)
    atomic_json(a.output/'paper_normalization_sensitivity.json',sensitivity)
    atomic_json(a.output/'complete.json',{'plan':plan,'metrics':metrics})
    print(json.dumps({'stage':'complete','metrics':metrics}),flush=True)


if __name__=='__main__':main()
