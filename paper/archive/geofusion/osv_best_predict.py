"""Inference with an OSV-only original-StreetCLIP best-settings checkpoint."""
import argparse
import json
from pathlib import Path
from PIL import Image
import torch
from geobaseline.io import load_json
from .external_geometry import prepared_image
from .foundation_backbones import download_model,load_encoder
from .foundation_train import CountryHead
from .osv_pretrained_train import INITIALIZATION,fresh_lora
from .osv_best_views import VIEW_SPEC,encode_scene,encode_tiles,dense_features
from .osv_best_train import variant_rankings
from .streetclip_adapt import restore_adapters


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','models-root','image'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='auto');a=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else torch.device(a.device)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if state['initialization']!=INITIALIZATION or state['views']!=VIEW_SPEC:raise ValueError('Expected the new OSV-only view policy')
    native=download_model('streetclip',a.models_root)
    if load_json(native/'verified_weights.json')!=state['native_weights']:raise ValueError('Official pretrained backbone changed')
    model,processor=load_encoder('streetclip',native,device)
    fresh_lora(model,state['seed']);restore_adapters(model,state['adapters']);model.eval().requires_grad_(False)
    def head(weights):
        result=CountryHead(768,len(state['labels'])).to(device);result.load_state_dict(weights)
        return result.eval().requires_grad_(False)
    global_head=head(state['global_head']);local=head(state['local_head'])
    aux={name:head(weights) for name,weights in state['dense_heads'].items()}
    with Image.open(a.image) as raw:image=prepared_image(raw,ui_masks=False)
    with torch.no_grad():
        gx=encode_scene([image],model,processor,device);cx=encode_tiles([image],model,processor,device)
        logits=global_head(gx)
    dense={name:torch.from_numpy(value).to(device) for name,value in
        dense_features([image],model,processor,global_head,device,gx).items()}
    with torch.no_grad():
        predictions=variant_rankings(logits,cx,local,{'weight':state['local_lambda']},dense,aux,
            {name:{'weight':weight} for name,weight in state['dense_lambdas'].items()})
    print(json.dumps({'seed':state['seed'],'primary_variant':state['primary_variant'],
        'score_definition':'Uncalibrated logits, not probabilities',
        'predictions':{name:[{'country':state['labels'][i],'score':s} for i,s in zip(ids[0].tolist(),scores[0].tolist())]
            for name,(ids,scores) in predictions.items()}},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
