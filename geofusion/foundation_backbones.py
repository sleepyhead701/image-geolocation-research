"""Official pinned StreetCLIP vision encoder; no remote Python model code."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from geobaseline.io import file_sha256
from geobaseline.preprocessing import mask_interface
from .residual_cache import atomic_json
FOUNDATION_VERSION = 1
MODELS = {'streetclip': {'repo': 'geolocal/StreetCLIP',
    'revision': 'e3561ba2ad9bf14c9efd6b0092607b8497efbfea',
    'weights': 'pytorch_model.bin', 'pooling': 'image_embeds', 'canvas_size': 336}}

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
    if key != 'streetclip':
        raise ValueError('This distribution contains only StreetCLIP')
    from transformers import AutoImageProcessor, CLIPVisionModelWithProjection
    processor = AutoImageProcessor.from_pretrained(str(directory), local_files_only=True, use_fast=False)
    model, loading = CLIPVisionModelWithProjection.from_pretrained(
        str(directory), local_files_only=True, output_loading_info=True)
    if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise RuntimeError('Incomplete pretrained vision weights: '+str(loading))
    return model.requires_grad_(False).eval().to(device), processor


def prepare_inputs(key, images, processor):
    if key != 'streetclip':
        raise ValueError('Expected StreetCLIP')
    fill = tuple(round(255*x) for x in processor.image_mean)
    from .streetclip_views import image_canvas
    images = [image_canvas(mask_interface(image), 336, 336, fill) for image in images]
    return processor(images=images, return_tensors='pt', do_resize=False, do_center_crop=False)


def encode(key, images, model, processor, device):
    inputs = {k: v.to(device) for k, v in prepare_inputs(key, images, processor).items()}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16,
                                               enabled=device.type=='cuda'):
        values = model(**inputs).image_embeds
    features = F.normalize(values.float(), dim=1)
    if features.ndim != 2 or not torch.isfinite(features).all():
        raise RuntimeError('Invalid vision features')
    return features
