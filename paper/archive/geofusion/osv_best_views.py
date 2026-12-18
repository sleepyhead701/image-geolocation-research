"""OSV views: original aspect ratio, footer redaction, never GeoGuessr UI masks."""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from .external_geometry import prepared_image
from .streetclip_views import image_canvas,overlapping_tiles,clip_views
from .streetclip_xai_regions import candidate_maps

SIZE=(672,294)
FOOTER_FRACTION=14/224
VIEW_SPEC={'canvas_width_height':[672,294],'preserve_aspect_ratio':True,
    'geoguessr_ui_masks':False,'osv_footer_fraction':FOOTER_FRACTION,
    'crop_count':4,'crop_fraction_each_axis':.65,'crop_canvas':336,
    'attribution':'Predicted global Top5, Finer-CAM gamma1, max normalized candidate maps',
    'dense_features':'Value-path residual/MLP/post-layernorm/projection; L2 normalized',
    'dense_validity':'Exclude letterbox and OSV redacted footer; preserve scene corners'}


def scene_pixels(images,processor,device,size=SIZE):
    """Input images have already been footer-redacted by MixedImages."""
    fill=tuple(round(255*v) for v in processor.image_mean)
    canvases=[image_canvas(image,*size,fill) for image in images]
    return processor(images=canvases,return_tensors='pt',do_resize=False,
        do_center_crop=False)['pixel_values'].to(device)


def encode_scene(images,model,processor,device,size=SIZE):
    pixels=scene_pixels(images,processor,device,size)
    with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        feature=model(pixel_values=pixels,interpolate_pos_encoding=True).image_embeds
    feature=F.normalize(feature.float(),dim=1)
    if not torch.isfinite(feature).all():raise ValueError('Non-finite OSV scene embedding')
    return feature


@torch.inference_mode()
def native_features(key,images,model,processor,device):
    if key!='streetclip':raise ValueError('Only the original StreetCLIP initialization is supported')
    return encode_scene([prepared_image(image,ui_masks=False) for image in images],model,processor,device)


@torch.inference_mode()
def encode_tiles(images,model,processor,device):
    # Redaction occurs in the original image, never again inside a local crop.
    tiles=[tile for image in images for tile in overlapping_tiles(image)]
    vectors=torch.cat([clip_views(tiles[i:i+16],model,processor,device,336)
        for i in range(0,len(tiles),16)])
    return vectors.reshape(len(images),4,-1)


def dense_features(images,model,processor,head,device,expected=None):
    pixels=scene_pixels(images,processor,device)
    if expected is None:
        with torch.inference_mode():
            expected=encode_scene(images,model,processor,device)
    with torch.no_grad():candidates=head(expected).topk(5,dim=1).indices
    evidence=candidate_maps(model,head,pixels,candidates,[image.size for image in images],
        ui_masks=False,footer_fraction=FOOTER_FRACTION)
    with torch.no_grad():
        difference=float((head(evidence['global'])-head(expected)).abs().max())
        cosine=(evidence['global']*expected).sum(1)
    if difference>.03 or not bool((cosine>.999).all()):
        raise ValueError('Attribution changed the OSV encoder forward: '+str(difference))
    result={key:evidence[key].astype('float32') for key in ('uniform_dense','xai_dense')}
    for value in result.values():
        if not np.isfinite(value).all() or not np.allclose(np.linalg.norm(value,axis=-1),1,atol=.001):
            raise ValueError('Invalid normalized OSV dense embedding')
    return result
