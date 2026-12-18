"""Infer all 124 country labels from one raw image and a frozen-feature head."""
import argparse
import json
from pathlib import Path

from PIL import Image,ImageOps
import torch

from .foundation_backbones import MODELS,FOUNDATION_VERSION,load_encoder,encode,download_model
from .foundation_train import CountryHead
from .residual_cache import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['image','checkpoint','models-root','output']:parser.add_argument('--'+name,required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint.get('foundation_version')!=FOUNDATION_VERSION or checkpoint['spec']['smoke_run']:
        raise ValueError('Use a completed foundation head, not a smoke checkpoint')
    spec=checkpoint['spec'];key=spec['encoder'];labels=spec['labels']
    if MODELS[key]!=spec['model_spec']:raise ValueError('Pretrained revision differs from training')
    directory=download_model(key,args.models_root)
    if directory is None:raise RuntimeError('Provider approval required for '+key)
    device=torch.device(args.device)
    model,processor=load_encoder(key,directory,device)
    head=CountryHead(checkpoint['dimension'],len(labels),spec['head']['kind'],spec['config']['cosine_scale']).to(device)
    head.load_state_dict(checkpoint['model']);head.eval()
    with Image.open(args.image) as raw:image=ImageOps.exif_transpose(raw).convert('RGB')
    with torch.inference_mode():
        features=encode(key,[image],model,processor,device)
        values,ids=head(features).softmax(1)[0].topk(5)
    result={'encoder':key,'head':spec['head']['name'],'seed':spec['seed'],
            'top5':[{'label':labels[i],'score':float(v)} for i,v in zip(ids.tolist(),values.tolist())],
            'note':'Raw classifier logits at inference; no second prior correction. Scores are uncalibrated.'}
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'prediction.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
