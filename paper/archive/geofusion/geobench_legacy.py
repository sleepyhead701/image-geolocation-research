"""Isolated InternVL2.5 adapter for its reviewed, pinned official model code."""
import numpy as np
from PIL import Image
import torch


def dynamic_tiles(image,max_tiles=12,side=448):
    # Match the released model's dynamic aspect-ratio grid and thumbnail policy.
    ratio=image.width/image.height
    grids=sorted({(w,h) for w in range(1,max_tiles+1) for h in range(1,max_tiles+1)
                  if w*h<=max_tiles},key=lambda wh:wh[0]*wh[1])
    chosen=(1,1);distance=float('inf')
    for w,h in grids:
        error=abs(ratio-w/h)
        if error<distance or (error==distance and image.width*image.height>.5*side*side*w*h):
            chosen=(w,h);distance=error
    w,h=chosen;canvas=image.resize((side*w,side*h))
    tiles=[canvas.crop((x*side,y*side,(x+1)*side,(y+1)*side)) for y in range(h) for x in range(w)]
    if len(tiles)>1:tiles.append(image.resize((side,side)))
    return tiles


class InternVLRunner:
    def __init__(self,directory):
        from transformers import AutoModel,AutoTokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(directory,trust_remote_code=True,
            local_files_only=True,use_fast=False)
        self.model,loading=AutoModel.from_pretrained(directory,trust_remote_code=True,
            local_files_only=True,torch_dtype=torch.bfloat16,use_safetensors=True,
            low_cpu_mem_usage=True,use_flash_attn=False,output_loading_info=True)
        if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
            raise ValueError('Released InternVL weights did not fully initialize: '+str(loading))
        self.model.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def __call__(self,image,prompt,max_tokens):
        mean=torch.tensor([.485,.456,.406])[:,None,None]
        std=torch.tensor([.229,.224,.225])[:,None,None]
        tiles=[]
        for tile in dynamic_tiles(image):
            tile=tile.resize((448,448),Image.Resampling.BICUBIC)
            values=torch.from_numpy(np.asarray(tile,dtype=np.float32).copy()).permute(2,0,1)/255.
            tiles.append((values-mean)/std)
        pixels=torch.stack(tiles).cuda().to(torch.bfloat16)
        return self.model.chat(self.tokenizer,pixels,'<image>\n'+prompt,
            {'do_sample':False,'max_new_tokens':max_tokens},history=None,return_history=False)
