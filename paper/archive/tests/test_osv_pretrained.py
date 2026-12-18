import copy
import json
from pathlib import Path

import pytest
import torch
from transformers import CLIPVisionConfig,CLIPVisionModelWithProjection

from geofusion.osv_pretrained_train import fresh_lora,fresh_local,training_rows,INITIALIZATION,read_protocol


def tiny_native():
    config=CLIPVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                           num_attention_heads=2,image_size=28,patch_size=14,projection_dim=8)
    return CLIPVisionModelWithProjection(config).eval()


def test_native_lora_starts_without_any_finetuned_residual_and_preserves_forward():
    torch.manual_seed(406)
    model=tiny_native();pixels=torch.randn(2,3,28,28)
    with torch.no_grad():before=model(pixel_values=pixels).image_embeds.clone()
    proof=fresh_lora(model,406)
    with torch.no_grad():after=model(pixel_values=pixels).image_embeds
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    assert proof['zero_initialized_residual']
    trainable={name for name,p in model.named_parameters() if p.requires_grad}
    assert trainable and all('lora_' in name for name in trainable)
    for name,p in model.named_parameters():
        if 'lora_b' in name:assert torch.count_nonzero(p)==0


def test_new_heads_are_seeded_and_independent_of_prior_classifier_weights():
    a=fresh_local(8,124,406,torch.device('cpu'))
    b=fresh_local(8,124,406,torch.device('cpu'))
    c=fresh_local(8,124,407,torch.device('cpu'))
    torch.testing.assert_close(a.linear.weight,b.linear.weight,rtol=0,atol=0)
    assert not torch.equal(a.linear.weight,c.linear.weight)
    assert a.linear.weight.shape==(124,8)


def test_native_runner_has_no_geo_checkpoint_loader_or_cli_input():
    import ast
    import geofusion.osv_pretrained_train as module
    tree=ast.parse(Path(module.__file__).read_text())
    calls={node.func.id for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name)}
    assert not calls&{'load_heads','verify_sources','baseline_subset','encoder_preflight'}
    assert INITIALIZATION=='original-streetclip-pretrained-osv-only'
    assert module.MODELS['streetclip']['repo']=='geolocal/StreetCLIP'
    assert module.MODELS['streetclip']['revision']=='e3561ba2ad9bf14c9efd6b0092607b8497efbfea'


def test_native_runner_rejects_replay_or_wrong_dataset_size(tmp_path):
    marker=tmp_path/'complete.json'
    marker.write_text(json.dumps({'split_counts':{'train':100000,'val':10000,'test':10000},'original_train_replay_images':34997}))
    with pytest.raises(ValueError,match='sealed OSV'):read_protocol(tmp_path)
    marker.write_text(json.dumps({'split_counts':{'train':99999,'val':10000,'test':10000},'original_train_replay_images':0}))
    with pytest.raises(ValueError,match='sealed OSV'):read_protocol(tmp_path)
    with pytest.raises(ValueError,match='Only OSV'):training_rows([{'domain':'old','split':'train','relative_path':'x.jpg'}])
