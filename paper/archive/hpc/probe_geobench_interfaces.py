"""Verify released model interfaces on meta tensors; never allocate a GPU."""
import argparse
import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path
import torch
from huggingface_hub import snapshot_download

ROOT=Path('/datastore/binhvp/DinhThienPhuc')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('internvl','peft'))
    p.add_argument('--source',required=True,type=Path);a=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert a.source.resolve().is_relative_to(ROOT)
    sys.path.insert(0,str(a.source))
    torch.set_num_threads(1)
    from accelerate import init_empty_weights
    from transformers import AutoConfig
    results=[]
    for path in sorted((a.source/'benchmark_specs').glob('*.json')):
        spec=json.loads(path.read_text());destination=ROOT/'models/geobench'/(spec['key']+'_'+spec['revision'][:12])
        if a.stage=='internvl':
            from transformers import AutoModel,AutoTokenizer
            snapshot_download(spec['repo'],revision=spec['revision'],local_dir=destination,
                token=False,allow_patterns=['*.json','*.py','*.model','*.txt'])
            import hashlib
            for name,expected_sha in spec['reviewed_source_sha256'].items():
                assert hashlib.sha256((destination/name).read_bytes()).hexdigest()==expected_sha
            config=AutoConfig.from_pretrained(destination,local_files_only=True,trust_remote_code=True)
            tokenizer=AutoTokenizer.from_pretrained(destination,local_files_only=True,trust_remote_code=True,use_fast=False)
            with init_empty_weights():
                model=AutoModel.from_config(config,trust_remote_code=True,use_flash_attn=False,torch_dtype=torch.bfloat16)
            results.append({'model':spec['key'],'parameters':sum(p.numel() for p in model.parameters()),
                'has_chat':callable(getattr(model,'chat',None)),'tokenizer':type(tokenizer).__name__,
                'all_parameters_meta':all(p.is_meta for p in model.parameters())})
        else:
            from transformers import AutoModelForImageTextToText
            from peft import PeftConfig,get_peft_model,get_peft_model_state_dict
            from safetensors import safe_open
            base=spec['base_model'];base_dir=destination.parent/('base_'+base['revision'][:12])
            snapshot_download(base['repo'],revision=base['revision'],local_dir=base_dir,
                token=False,allow_patterns=['config.json'])
            snapshot_download(spec['repo'],revision=spec['revision'],local_dir=destination,
                token=False,allow_patterns=['adapter_config.json','adapter_model.safetensors'])
            config=AutoConfig.from_pretrained(base_dir,local_files_only=True,trust_remote_code=False)
            adapter=PeftConfig.from_pretrained(destination,local_files_only=True)
            with init_empty_weights():
                model=AutoModelForImageTextToText.from_config(config,torch_dtype=torch.float16)
                adapted=get_peft_model(model,adapter)
            actual=get_peft_model_state_dict(adapted)
            with safe_open(destination/'adapter_model.safetensors',framework='pt',device='cpu') as f:
                released={key:tuple(f.get_slice(key).get_shape()) for key in f.keys()}
            missing=sorted(set(released)-set(actual));extra=sorted(set(actual)-set(released))
            mismatch=[key for key in set(released)&set(actual) if released[key]!=tuple(actual[key].shape)]
            from geofusion.geobench_peft import normalize_adapter_state
            normalized,mapping=normalize_adapter_state({k:SimpleNamespace(shape=v) for k,v in released.items()},actual)
            results.append({'model':spec['key'],'released_tensors':len(released),'constructed_tensors':len(actual),
                'missing':missing[:8],'extra':extra[:8],'shape_mismatch':mismatch[:8],
                'all_parameters_meta':all(p.is_meta for p in adapted.parameters()),
                'adapter_matches_current_native_architecture':not(missing or extra or mismatch),
                'adapter_matches_after_explicit_bijective_rename':set(normalized)==set(actual),
                'mapped_tensors':len(mapping)})
        del model
    print(json.dumps({'stage':a.stage,'results':results,'GPU_used':False}),flush=True)


if __name__=='__main__':main()
