"""Run one exported checkpoint of the selected method on a new image."""
import argparse
import json
from pathlib import Path
from PIL import Image,ImageOps
import torch
from geobaseline.io import load_json
from .foundation_backbones import download_model,load_encoder
from .foundation_train import CountryHead
from .streetclip_adapt import attach_lora,restore_adapters,encode_train
from .streetclip_views import encode_e2_tiles
from .streetclip_rerank import local_scores,rerank


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','models-root','image'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='auto');a=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else torch.device(a.device)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if len(state['labels'])!=124 or state['size']!=[672,294] or state['crop_size']!=336:
        raise ValueError('Expected a portable LoRA672 candidate-rerank checkpoint')
    native=download_model('streetclip',a.models_root)
    if state['native_weights']!=load_json(native/'verified_weights.json'):
        raise ValueError('The official backbone differs from training initialization')
    encoder,processor=load_encoder('streetclip',native,device)
    attach_lora(encoder,state['lora']);restore_adapters(encoder,state['adapters'])
    encoder.eval().requires_grad_(False)
    head=CountryHead(768,124).to(device);head.load_state_dict(state['head']);head.eval()
    local=CountryHead(768,124).to(device);local.load_state_dict(state['local_head']);local.eval()
    with Image.open(a.image) as source:image=ImageOps.exif_transpose(source).convert('RGB')
    with torch.inference_mode():
        global_logits=head(encode_train([image],encoder,processor,device,(672,294)))
        crops=encode_e2_tiles([image],encoder,processor,device)
        ids,scores=rerank(global_logits,local_scores(local,crops,'classwise'),state['lambda'])
    result={'seed':state['seed'],'lambda':state['lambda'],'image':str(a.image),
        'predictions':[{'country':state['labels'][i],'score':score} for i,score in zip(ids[0].tolist(),scores[0].tolist())],
        'score_definition':'Uncalibrated global logit plus lambda times local log-mean-exp; not a probability'}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
