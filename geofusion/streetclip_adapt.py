"""LoRA on q/v projections of the last two StreetCLIP vision blocks."""
import torch
from torch import nn
from torch.nn import functional as F
from geobaseline.preprocessing import mask_interface
from .streetclip_views import image_canvas

class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))


def attach_lora(model, config):
    model.requires_grad_(False)
    layers = model.vision_model.encoder.layers
    for layer in layers[-config['last_blocks']:]:
        for name in ('q_proj', 'v_proj'):
            base = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LoRALinear(base, config['rank'], config['alpha']))
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def adapted_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def restore_adapters(model, state):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError('LoRA parameter names changed')
    for name, value in state.items():
        parameters[name].copy_(value)


def encode_train(images, model, processor, device, size, mask_ui=True):
    fill = tuple(round(255 * value) for value in processor.image_mean)
    canvases = [image_canvas(mask_interface(im) if mask_ui else im, *size, fill) for im in images]
    pixels = processor(images=canvases, return_tensors='pt', do_resize=False,
                       do_center_crop=False)['pixel_values'].to(device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        values = model(pixel_values=pixels, interpolate_pos_encoding=True).image_embeds
    return F.normalize(values.float(), dim=1)
