"""StreetCLIP token interventions, attention summaries and measured encoder costs."""

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from .crop_mechanism_views import patch_area


def token_indices(views, patch):
    # Keep boundary patches, even when part of their area is padding, and always keep CLS.
    return [np.concatenate(([0],np.flatnonzero(patch_area(v.visible,v.image.size,patch)>0)+1)) for v in views]


@contextmanager
def eager_attention(vision):
    config = vision.config
    previous = config._attn_implementation
    try:
        config._attn_implementation = 'eager'
        yield
    finally:
        config._attn_implementation = previous


def synchronize(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def _encoder_projection(model, hidden, mask=None):
    vision = model.vision_model
    encoded = vision.encoder(inputs_embeds=hidden,attention_mask=mask,output_attentions=False)
    return model.visual_projection(vision.post_layernorm(encoded.last_hidden_state[:,0,:]))


def _pruned_projection(model, hidden, indices):
    # Bucket by length rather than padding a shorter sequence back up. Gather *after*
    # absolute positions are added, so retained embeddings use their original positions.
    buckets = defaultdict(list)
    for row, kept in enumerate(indices):
        buckets[len(kept)].append(row)
    parts = [None]*len(indices)
    for rows in buckets.values():
        row_ids = torch.as_tensor(rows,device=hidden.device)
        columns = torch.as_tensor(np.stack([indices[i] for i in rows]),device=hidden.device)
        projected = _encoder_projection(model,hidden[row_ids[:,None],columns])
        for row, value in zip(rows,projected.unbind(0)):
            parts[row] = value
    return torch.stack(parts)


def attention_summary(attentions, views, patch):
    core = np.stack([patch_area(v.core,v.image.size,patch) for v in views])
    visible = np.stack([patch_area(v.visible,v.image.size,patch) for v in views])
    # Fractional boundary patches are apportioned geometrically. This is a
    # descriptive summary of CLS attention, not a pixel-level attribution.
    cls_attention = torch.stack([a[:,:,0,:].float().mean(1) for a in attentions],dim=1).cpu().numpy()
    spatial = cls_attention[:,:,1:]
    return [{'layers':[{'layer':layer,'cls_self':float(cls_attention[i,layer,0]),
                        'core':float(spatial[i,layer]@core[i]),
                        'other_visible':float(spatial[i,layer]@(visible[i]-core[i])),
                        'padding':float(spatial[i,layer]@(1-visible[i])),
                        'core_enrichment_over_uniform_spatial':float((spatial[i,layer]@core[i])/
                            max(spatial[i,layer].sum(),1e-12)/max(core[i].mean(),1e-12))}
                       for layer in range(len(attentions))],
             'core_patch_equivalents':float(core[i].sum()), 'visible_patch_equivalents':float(visible[i].sum())}
            for i in range(len(views))]


@torch.inference_mode()
def encode_rendered(model, processor, views, device, token_mode='full', collect_attention=False,
                    measure=True, amp=True):
    vision = model.vision_model
    patch = int(vision.config.patch_size)
    canvas = views[0].image.size
    if any(v.image.size!=canvas for v in views):
        raise ValueError('A batch must have a common input canvas')
    full_tokens = (canvas[0]//patch)*(canvas[1]//patch)+1
    interpolate = canvas != (vision.config.image_size,)*2
    if collect_attention and token_mode!='full':
        raise ValueError('Attention observation uses the unchanged full-sequence path')
    inputs = processor(images=[v.image for v in views],return_tensors='pt',do_resize=False,do_center_crop=False)
    pixels = inputs['pixel_values'].to(device)
    if pixels.shape[-2:]!=canvas[::-1]:
        raise ValueError('Processor changed the controlled canvas')
    keep = token_indices(views,patch) if token_mode!='full' else None
    if measure:
        synchronize(device)
    start = perf_counter()
    with torch.autocast(device.type,dtype=torch.float16,enabled=amp and device.type=='cuda'):
        if token_mode=='full':
            if collect_attention:
                with eager_attention(vision):
                    out = model(pixel_values=pixels,interpolate_pos_encoding=interpolate,output_attentions=True)
            else:
                out = model(pixel_values=pixels,interpolate_pos_encoding=interpolate)
            embedding = out.image_embeds
        else:
            if vision.config._attn_implementation not in ('eager','sdpa'):
                raise ValueError('Padding intervention requires eager or SDPA attention')
            hidden = vision.pre_layrnorm(vision.embeddings(pixels,interpolate_pos_encoding=interpolate))
            if hidden.shape[1]!=full_tokens:
                raise ValueError('Actual StreetCLIP token grid differs from the geometric grid')
            if token_mode=='mask_padding':
                allowed = np.zeros((len(views),full_tokens),dtype=bool)
                for i, ids in enumerate(keep):
                    allowed[i,ids] = True
                allowed = torch.as_tensor(allowed,device=hidden.device)[:,None,None,:]
                mask = torch.zeros(allowed.shape,dtype=hidden.dtype,device=hidden.device)
                embedding = _encoder_projection(model,hidden,mask.masked_fill(~allowed,float('-inf')))
            elif token_mode=='prune_padding':
                embedding = _pruned_projection(model,hidden,keep)
            else:
                raise ValueError(f'Unknown token intervention: {token_mode}')
    embedding = normalize(embedding.float(),dim=1)
    if measure:
        synchronize(device)
    seconds = perf_counter()-start if measure else None
    if not torch.isfinite(embedding).all():
        raise ValueError('Non-finite StreetCLIP crop embeddings')
    diagnostics = attention_summary(out.attentions,views,patch) if collect_attention else None
    counts = [len(seq) for seq in keep] if token_mode=='prune_padding' else [full_tokens]*len(views)
    accessible = [len(seq) for seq in keep] if keep is not None else counts
    return embedding, {'seconds_excluding_preprocess':seconds,'transformer_tokens':counts,
                       'accessible_tokens':accessible,'input_tokens':full_tokens,
                       'attention_pair_proxy':sum(n*n for n in counts)}, diagnostics
