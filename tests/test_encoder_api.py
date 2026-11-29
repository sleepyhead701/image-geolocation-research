import torch
from PIL import Image

from geofusion.foundation_backbones import load_encoder
from geofusion.foundation_train import CountryHead
from geofusion.streetclip_adapt import attach_lora, encode_train
from geofusion.streetclip_views import encode_e2_tiles


def test_real_transformers_api_rectangular_lora_gradient_and_four_crops(tmp_path):
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection
    torch.manual_seed(406)
    # Large synthetic patches keep this API/gradient regression cheap on CPU.
    config=CLIPVisionConfig(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                           num_attention_heads=4,image_size=336,patch_size=112,projection_dim=8)
    CLIPVisionModelWithProjection(config).save_pretrained(tmp_path)
    CLIPImageProcessor(size={'shortest_edge':336},crop_size={'height':336,'width':336}).save_pretrained(tmp_path)
    model,processor=load_encoder('streetclip',tmp_path,torch.device('cpu'))
    images=[Image.new('RGB',(112,56),(40,100,170)),Image.new('RGB',(112,56),(170,80,20))]
    before=encode_train(images,model,processor,torch.device('cpu'),(672,294))
    adapters=attach_lora(model,{'last_blocks':2,'rank':8,'alpha':16})
    after=encode_train(images,model,processor,torch.device('cpu'),(672,294))
    torch.testing.assert_close(before,after,atol=1e-6,rtol=1e-6)
    assert after.shape==(2,8)
    loss=torch.nn.functional.cross_entropy(CountryHead(8,6)(after),torch.tensor([0,1]))
    loss.backward()
    gradients=[p.grad for p in adapters.values() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum()>0 for g in gradients)
    model.zero_grad(set_to_none=True);model.eval().requires_grad_(False)
    crops=encode_e2_tiles(images,model,processor,torch.device('cpu'))
    assert crops.shape==(2,4,8)
    torch.testing.assert_close(crops.norm(dim=-1),torch.ones(2,4),atol=1e-5,rtol=1e-5)
