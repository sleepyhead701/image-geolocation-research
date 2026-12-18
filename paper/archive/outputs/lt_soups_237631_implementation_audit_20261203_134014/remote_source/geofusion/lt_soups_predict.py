"""Inference with one dense merged backbone and the baseline candidate reranker."""
import argparse
import json
from pathlib import Path

from PIL import Image,ImageOps
import torch

from geobaseline.io import load_json
from .foundation_backbones import download_model,load_encoder
from .foundation_train import CountryHead
from .lt_soups_math import apply_deltas
from .lt_soups_suite import VERSION
from .streetclip_adapt import encode_train
from .streetclip_views import encode_e2_tiles
from .streetclip_rerank import local_scores,rerank


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','models-root','image'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='auto');args=parser.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else torch.device(args.device)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if state['version']!=VERSION or state['size']!=[672,294] or len(state['labels'])!=124:
        raise ValueError('Wrong GeoLocation LT-Soups bundle')
    native=download_model('streetclip',args.models_root)
    if load_json(native/'verified_weights.json')!=state['native_weights']:raise ValueError('Upstream model changed')
    model,processor=load_encoder('streetclip',native,device);apply_deltas(model,state['deltas'])
    head=CountryHead(768,124,scale=state['scale']).to(device);head.load_state_dict(state['head']);head.eval()
    local=CountryHead(768,124,scale=state['scale']).to(device);local.load_state_dict(state['local_head']);local.eval()
    with Image.open(args.image) as source:image=ImageOps.exif_transpose(source).convert('RGB')
    with torch.inference_mode():
        base=head(encode_train([image],model,processor,device,(672,294)))
        crops=encode_e2_tiles([image],model,processor,device)
        ids,scores=rerank(base,local_scores(local,crops,'classwise'),state['lambda'])
    print(json.dumps({'seed':state['seed'],'predictions':[{'country':state['labels'][i],'score':score}
        for i,score in zip(ids[0].tolist(),scores[0].tolist())],
        'score_definition':'Uncalibrated logit plus candidate-specific crop score'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
