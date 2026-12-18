"""Pinned, native HF vision encoders; no remote model code is executed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from geobaseline.io import file_sha256
from geobaseline.preprocessing import mask_interface
from .residual_cache import atomic_json

FOUNDATION_VERSION = 1
MODELS = {
    'siglip2':{'repo':'google/siglip2-base-patch16-naflex',
               'revision':'b53b807d3a2d5e2b3911292f2d69e5341cdc064c',
               'weights':'model.safetensors','pooling':'pooler_output','max_num_patches':512},
    'streetclip':{'repo':'geolocal/StreetCLIP',
                  'revision':'e3561ba2ad9bf14c9efd6b0092607b8497efbfea',
                  'weights':'pytorch_model.bin','pooling':'image_embeds','canvas_size':336},
    'dinov3':{'repo':'facebook/dinov3-vitb16-pretrain-lvd1689m',
              'revision':'5931719e67bbdb9737e363e781fb0c67687896bc',
              'weights':'model.safetensors','pooling':'cls_token','canvas_size':336},
    'dinov2':{'repo':'facebook/dinov2-base',
              'revision':'f9e44c814b77203eaa57a6bdbbd535f21ede1415',
              'weights':'model.safetensors','pooling':'cls_token','canvas_size':336}
}


def download_model(key, models_root, token=False):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError
    spec=MODELS[key]
    destination=Path(models_root)/(key+'_'+spec['revision'][:12])
    destination.mkdir(parents=True,exist_ok=True)
    required=['config.json','preprocessor_config.json',spec['weights']]
    marker=destination/'verified_weights.json'
    if marker.exists():
        prior=json.loads(marker.read_text())
        if prior.get('spec')!=spec:
            raise ValueError('Pretrained checkpoint specification changed')
        for name,digest in prior['sha256'].items():
            if file_sha256(destination/name)!=digest:
                raise ValueError('Pretrained checkpoint bytes changed: '+name)
        return destination
    if not all((destination/name).is_file() for name in required):
        try:
            snapshot_download(spec['repo'],revision=spec['revision'],local_dir=str(destination),
                              allow_patterns=required,token=token,max_workers=3)
        except GatedRepoError:
            atomic_json(destination/'access_required.json',{'model':key,'repo':spec['repo'],
                'status':'provider_access_required','weights_not_substituted':True})
            return None
    if not all((destination/name).is_file() for name in required):
        raise RuntimeError('Incomplete model download: '+key)
    atomic_json(marker,{'spec':spec,'sha256':{name:file_sha256(destination/name) for name in required}})
    return destination


def load_encoder(key, directory, device):
    from transformers import AutoImageProcessor,AutoModel,CLIPVisionModelWithProjection,Siglip2VisionModel
    processor=AutoImageProcessor.from_pretrained(str(directory),local_files_only=True,use_fast=False)
    if key=='siglip2':
        model,loading=Siglip2VisionModel.from_pretrained(str(directory),local_files_only=True,output_loading_info=True)
    elif key=='streetclip':
        model,loading=CLIPVisionModelWithProjection.from_pretrained(str(directory),local_files_only=True,output_loading_info=True)
    elif key in ('dinov2','dinov3'):
        model,loading=AutoModel.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False,output_loading_info=True)
    else:
        raise ValueError('Unknown backbone '+key)
    if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise RuntimeError('Refusing partially initialized pretrained vision encoder: '+str(loading))
    model.requires_grad_(False).eval().to(device)
    return model,processor


def prepare_inputs(key,images,processor):
    """Mask identical UI regions for all models and preserve all scene content."""
    images=[mask_interface(image) for image in images]
    if key=='siglip2':
        return processor(images=images,return_tensors='pt',max_num_patches=MODELS[key]['max_num_patches'])
    size=MODELS[key]['canvas_size']
    fill=tuple(round(255*x) for x in processor.image_mean)
    prepared=[]
    for image in images:
        ratio=min(size/image.width,size/image.height)
        resized=image.resize((max(1,round(image.width*ratio)),max(1,round(image.height*ratio))),Image.Resampling.BICUBIC)
        canvas=Image.new('RGB',(size,size),fill)
        canvas.paste(resized,((size-resized.width)//2,(size-resized.height)//2))
        prepared.append(canvas)
    return processor(images=prepared,return_tensors='pt',do_resize=False,do_center_crop=False)


def encode(key,images,model,processor,device):
    inputs={k:v.to(device) for k,v in prepare_inputs(key,images,processor).items()}
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        output=model(**inputs)
    if key=='siglip2':
        features=output.pooler_output
    elif key=='streetclip':
        features=output.image_embeds
    else:
        features=output.last_hidden_state[:,0]
    features=F.normalize(features.float(),dim=1)
    if features.ndim!=2 or not torch.isfinite(features).all():
        raise RuntimeError('Invalid encoder features')
    return features
