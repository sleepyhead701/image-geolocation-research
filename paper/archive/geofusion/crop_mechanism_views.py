"""Paired pixel interventions for the frozen StreetCLIP crop mechanism study."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from PIL import Image, ImageFilter

from .streetclip_views import image_canvas, overlapping_tiles


CANVAS = (448, 336)
GLOBAL_CANVAS = (672, 294)
CROP_CANVAS = (336, 336)
CORE = .65
SCALES = {'small':.77,'large':1.}


@dataclass(frozen=True)
class Arm:
    scale: str = 'small'
    extent: float = CORE
    blur_context: bool = False
    core_sampling: float = 1.
    padding: str = 'mean'
    shift_patches: tuple[int, int] = (0, 0)
    token_mode: str = 'full'
    grid_extra_patches: int = 0
    legacy: bool = False


ARMS = {'native_e2':Arm(legacy=True)}
for scale, scope in product(SCALES, (.65, .85, 1.)):
    ARMS[f'{scale}_scope_{round(100*scope)}'] = Arm(scale=scale,extent=scope)
ARMS.update({
    'small_scope_85_blur_context':Arm(extent=.85,blur_context=True),
    'small_scope_100_blur_context':Arm(extent=1.,blur_context=True),
    'small_scope_65_lower_detail':Arm(core_sampling=.77),
    'large_scope_65_lower_detail':Arm(scale='large',core_sampling=.77),
    'small_scope_65_gray_padding':Arm(padding='gray'),
    'small_scope_65_edge_padding':Arm(padding='edge'),
    'small_scope_65_upper_left':Arm(shift_patches=(-2,-2)),
    'small_scope_65_lower_right':Arm(shift_patches=(2,2)),
    'small_scope_65_larger_grid':Arm(grid_extra_patches=2),
    'small_scope_65_mask_padding':Arm(token_mode='mask_padding'),
    'small_scope_65_prune_padding':Arm(token_mode='prune_padding'),
})
OBJECT_ARMS = ('object_only_lower_detail','matched_background_lower_detail')
ARMS.update({name:Arm() for name in OBJECT_ARMS})


CONTRASTS = {
    'display_scale_at_fixed_scope_65':('large_scope_65','small_scope_65'),
    'display_scale_at_fixed_scope_85':('large_scope_85','small_scope_85'),
    'display_scale_at_fixed_scope_100':('large_scope_100','small_scope_100'),
    'extent_85_vs_65_at_small_scale':('small_scope_85','small_scope_65'),
    'extent_100_vs_85_at_small_scale':('small_scope_100','small_scope_85'),
    'extent_85_vs_65_at_large_scale':('large_scope_85','large_scope_65'),
    'extent_100_vs_85_at_large_scale':('large_scope_100','large_scope_85'),
    'context_detail_at_scope_85':('small_scope_85','small_scope_85_blur_context'),
    'context_detail_at_scope_100':('small_scope_100','small_scope_100_blur_context'),
    'resolution_only_small':('small_scope_65','small_scope_65_lower_detail'),
    'resolution_only_large':('large_scope_65','large_scope_65_lower_detail'),
    'gray_vs_mean_padding':('small_scope_65_gray_padding','small_scope_65'),
    'edge_vs_mean_padding':('small_scope_65_edge_padding','small_scope_65'),
    'shift_upper_left':('small_scope_65_upper_left','small_scope_65'),
    'shift_lower_right':('small_scope_65_lower_right','small_scope_65'),
    'add_padding_and_change_interpolated_position_grid':('small_scope_65_larger_grid','small_scope_65'),
    'remove_padding_from_attention':('small_scope_65_mask_padding','small_scope_65'),
    'skip_masked_token_computation':('small_scope_65_prune_padding','small_scope_65_mask_padding'),
}


def quadrant_box(width, height, extent, tile):
    if not 0 < extent <= 1 or tile not in range(4):
        raise ValueError('Invalid box extent or tile id')
    x, y = (1-extent)*(tile%2), (1-extent)*(tile//2)
    return round(x*width),round(y*height),round((x+extent)*width),round((y+extent)*height)


def fitted_size(size, canvas, scale=1.):
    r = min(c/s for c,s in zip(canvas,size))*scale
    return tuple(max(1,round(v*r)) for v in size)


def native_scale_geometry(size, tile, box=None):
    """Geometric scale of the renderer; optional box is in source pixels."""
    crop_box = quadrant_box(*size,CORE,tile)
    x0,y0,x1,y1 = crop_box
    crop_size = (x1-x0,y1-y0)
    global_pixels = fitted_size(size,GLOBAL_CANVAS)
    local_pixels = fitted_size(crop_size,CROP_CANVAS)
    global_scale = tuple(p/s for p,s in zip(global_pixels,size))
    crop_scale = tuple(p/s for p,s in zip(local_pixels,crop_size))
    result = {'source_size':size,'crop_box':crop_box,'global_content_pixels':global_pixels,
              'crop_content_pixels':local_pixels,'crop_to_global_scale':[c/g for c,g in zip(crop_scale,global_scale)]}
    if box is not None:
        u0,v0,u1,v1 = box
        w,h = u1-u0,v1-v0
        if w <= 0 or h <= 0 or not (0<=u0<u1<=size[0] and 0<=v0<v1<=size[1]):
            raise ValueError('Object box must lie within the image')
        visible_w = max(0,min(u1,x1)-max(u0,x0))
        visible_h = max(0,min(v1,y1)-max(v0,y0))
        result.update(object_global_px=[w*global_scale[0],h*global_scale[1]],
                      object_visible_crop_px=[visible_w*crop_scale[0],visible_h*crop_scale[1]],
                      object_box_visible_fraction=visible_w*visible_h/(w*h),
                      object_fully_contained=visible_w==w and visible_h==h)
    return result


def scale_summary(image_ratios):
    ratios = np.asarray(image_ratios,dtype=float)
    if ratios.ndim!=3 or ratios.shape[1:]!=(4,2) or not len(ratios):
        raise ValueError('Expected four two-axis renderer ratios per image')
    return {'images':len(ratios),
            'per_image_mean_ratio_quantiles_xy':np.quantile(ratios.mean(1),[0,.1,.5,.9,1.],axis=0).tolist(),
            'fraction_images_all_four_crops_smaller_both_axes':float((ratios<1).all(axis=(1,2)).mean()),
            'fraction_images_all_four_crops_ratio_075_079_both_axes':float(((ratios>=.75)&(ratios<=.79)).all(axis=(1,2)).mean()),
            'unit':'Renderer pixel scale within the same visible source region, grouped per source image'}


@dataclass(frozen=True)
class Rendered:
    image: Image.Image
    visible: tuple[int,int,int,int]
    core: tuple[int,int,int,int]


def contains(outer,inner):
    return outer[0]<=inner[0]<inner[2]<=outer[2] and outer[1]<=inner[1]<inner[3]<=outer[3]


def render_quadrants(image, arm, fill, patch=14):
    """Input is already redacted once. Render real scene context without rescaling it per aperture."""
    image = image.convert('RGB')
    if arm.legacy:
        views = []
        for tile in overlapping_tiles(image):
            w,h = fitted_size(tile.size,CROP_CANVAS)
            x,y = (336-w)//2,(336-h)//2
            rect = (x,y,x+w,y+h)
            views.append(Rendered(image_canvas(tile,*CROP_CANVAS,fill),rect,rect))
        return views

    if patch<=0 or any(v%patch for v in CANVAS):
        raise ValueError('Configured canvas must be divisible by the checkpoint patch size')
    scaled_size = fitted_size(image.size,CANVAS,SCALES[arm.scale])
    resized = image.resize(scaled_size,Image.Resampling.BICUBIC)
    blurred = resized.filter(ImageFilter.GaussianBlur(radius=patch)) if arm.blur_context else resized
    width,height = [n+2*patch*arm.grid_extra_patches for n in CANVAS]
    grid_x,grid_y = (width-scaled_size[0])//2,(height-scaled_size[1])//2
    dx,dy = (patch*s for s in arm.shift_patches)

    def offset(bounds,x,y):
        a,b,c,d = bounds
        return (a+x,b+y,c+x,d+y)

    result = []
    for tile in range(4):
        core = quadrant_box(*scaled_size,CORE,tile)
        visible = quadrant_box(*scaled_size,arm.extent,tile)
        if not contains(visible,core):
            raise ValueError('Visible aperture must contain the reference core')
        vx,vy,_,_ = visible
        outer_pixels = blurred.crop(visible)
        core_pixels = resized.crop(core)
        if arm.core_sampling!=1.:
            dims = tuple(max(1,round(s*arm.core_sampling)) for s in core_pixels.size)
            core_pixels = core_pixels.resize(dims,Image.Resampling.LANCZOS).resize(core_pixels.size,Image.Resampling.BICUBIC)
        outer_pixels.paste(core_pixels,(core[0]-vx,core[1]-vy))
        origin_x,origin_y = grid_x+dx,grid_y+dy
        if arm.shift_patches!=(0,0):
            # Placement uses exactly the same pixel rectangle and patch phase as its reference.
            if arm.extent!=CORE:
                raise ValueError('Position intervention requires the isolated aperture')
        rect = offset(visible,origin_x,origin_y)
        mapped_core = offset(core,origin_x,origin_y)
        if not contains((0,0,width,height),rect):
            raise ValueError('Shift would clip the visible scene')
        if arm.padding=='edge':
            x0,y0,x1,y1 = rect
            canvas = Image.fromarray(np.pad(np.asarray(outer_pixels),((y0,height-y1),(x0,width-x1),(0,0)),mode='edge'))
        else:
            if arm.padding not in ('mean','gray'):
                raise ValueError('Unknown padding control')
            canvas = Image.new('RGB',(width,height),fill if arm.padding=='mean' else (128,128,128))
            canvas.paste(outer_pixels,rect[:2])
        result.append(Rendered(canvas,rect,mapped_core))
    return result


def patch_area(rect, canvas, patch):
    """Fraction of each ViT patch covered by the given rectangle, in row-major order."""
    width,height = canvas
    if width%patch or height%patch:
        raise ValueError('Rendering cannot silently drop pixels at the patch boundary')
    x0,y0,x1,y1 = rect
    x,y = np.arange(0,width,patch),np.arange(0,height,patch)
    coverage_x = np.maximum(0,np.minimum(x+patch,x1)-np.maximum(x,x0))/patch
    coverage_y = np.maximum(0,np.minimum(y+patch,y1)-np.maximum(y,y0))/patch
    return (coverage_y[:,None]*coverage_x[None,:]).ravel()


def render_object_controls(image, reference_views, boxes, patch=14):
    """Downsample a fully visible box and an equal-area non-object rectangle in separate copies."""
    width,height = fitted_size(image.size,CANVAS,SCALES['small'])
    dx,dy = (CANVAS[0]-width)//2,(CANVAS[1]-height)//2
    size = (width,height)
    projected = [(name,tuple(round(value*size[i%2])+(dx,dy)[i%2] for i,value in enumerate(rect)))
                 for name,rect in sorted(boxes)]
    object_views, background_views, interventions = [], [], []

    def disjoint(a,b):
        return a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1]

    def degrade(view, rect):
        canvas = view.image.copy()
        region = canvas.crop(rect)
        reduced = tuple(max(1,round(v*.77)) for v in region.size)
        canvas.paste(region.resize(reduced,Image.Resampling.LANCZOS).resize(region.size,Image.Resampling.BICUBIC),rect[:2])
        return Rendered(canvas,view.visible,view.core)

    for tile,reference in enumerate(reference_views):
        choice = None
        c0,c1,c2,c3 = reference.core
        for name,box in projected:
            if not contains(reference.core,box):
                continue
            w,h = box[2]-box[0],box[3]-box[1]
            if min(w,h)<8:
                continue
            candidates = [(int(x),int(y),int(x)+w,int(y)+h)
                          for x,y in product(np.linspace(c0,c2-w,9).round().astype(int),
                                             np.linspace(c1,c3-h,9).round().astype(int))]
            candidates = [rect for rect in candidates if all(disjoint(rect,other) for _,other in projected)]
            if candidates:
                # Prefer the same patch phase, then the nearest valid area. Labels and logits play no role.
                background = min(candidates,key=lambda r:((r[0]-box[0])%patch!=0 or (r[1]-box[1])%patch!=0,
                                                          abs(r[0]-box[0])+abs(r[1]-box[1]),r))
                choice = (name,box,background)
                break
        if choice is None:
            object_views.append(reference)
            background_views.append(reference)
            continue
        object_id, box, background = choice
        object_views.append(degrade(reference,box))
        background_views.append(degrade(reference,background))
        interventions.append({'tile':tile,'object_id':object_id,'object_box_on_canvas':box,
                              'control_box_on_canvas':background,'degraded_pixel_area':(box[2]-box[0])*(box[3]-box[1]),
                              'same_patch_phase':(background[0]-box[0])%patch==0 and (background[1]-box[1])%patch==0})
    return dict(zip(OBJECT_ARMS,(object_views,background_views))), interventions


def contrast_spec():
    return {'arms':{name:asdict(arm) for name,arm in ARMS.items()}, 'contrasts':CONTRASTS,
            'annotated_object_only_arms':list(OBJECT_ARMS),'annotated_object_vs_background_scope':'Eligible annotated images only',
            'factorial_interaction':{'scale_times_scope_85_vs_65':['large_scope_85','large_scope_65',
                                                                  'small_scope_85','small_scope_65']},
            'native_global_canvas':GLOBAL_CANVAS,'matched_canvas':CANVAS,'native_crop_canvas':CROP_CANVAS}
