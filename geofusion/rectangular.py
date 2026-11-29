"""The selected aspect-preserving rectangular frozen feature view."""
from geobaseline.preprocessing import mask_interface
from .streetclip_views import clip_views


def encode_resolution(key, images, model, processor, device, *, size=(672, 294)):
    return clip_views([mask_interface(image) for image in images], model, processor, device, size)
