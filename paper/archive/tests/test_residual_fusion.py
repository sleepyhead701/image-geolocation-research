"""Scientific invariants required before running the frozen-baseline suite."""
import copy
import numpy as np
import torch
import pytest
from PIL import Image

from geobaseline.model import build_model
from geofusion.residual import ResidualGeoFusion, state_signature
from geofusion.residual_data import ResidualDataset,prepare_sign_inputs
from geofusion.residual_cache import atomic_json


def make_model(**kwargs):
    torch.set_num_threads(2)
    torch.manual_seed(406)
    baseline = build_model(7,pretrained=False)
    return ResidualGeoFusion(baseline.state_dict(),7,pretrained_crop=False,branch_dropout=0.,**kwargs)


def batch():
    return {'scene_features':torch.randn(2,1280),'base_logits':torch.randn(2,7),
            'crops':torch.randn(2,2,3,64,64),'crop_mask':torch.tensor([[True,False],[True,True]]),
            'road':torch.rand(2,29),'scores':torch.tensor([[.8,0.],[.7,.9]]),
            'quality':torch.rand(2,2,4)}


def test_zero_initialized_fusion_matches_original_baseline_exactly():
    model = make_model().eval()
    data = batch(); data['road'][:,-2]=1
    image = torch.randn(2,3,64,128)
    with torch.no_grad():
        expected = model.baseline(image)
        actual = model(image,**{k:v for k,v in data.items() if k not in ['scene_features','base_logits']})
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    model.train()
    assert not model.baseline.training and all(not p.requires_grad for p in model.baseline.parameters())
    with torch.no_grad():
        actual = model.forward_cached(**data)
    torch.testing.assert_close(actual,data['base_logits'],atol=0,rtol=0)


def test_optimizer_updates_auxiliary_heads_and_gate_but_never_baseline():
    model = make_model()
    model.set_phase(False); model.train()
    data = batch();data['road'][:,-2]=1
    original = state_signature(model.baseline.state_dict())
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model.forward_cached(**data),torch.tensor([1,2]))
        loss.backward()
        optimizer.step()
    assert model.sign_delta[-1].weight.abs().sum()>0
    assert model.road_delta[-1].weight.abs().sum()>0
    assert model.sign_gate[-1].bias.grad.abs().sum()>0
    assert model.road_gate[-1].bias.grad.abs().sum()>0
    assert original==state_signature(model.baseline.state_dict())
    assert all(p.grad is None for p in model.baseline.parameters())
    model.assert_baseline_unchanged()


def test_missing_cues_cannot_change_logits_even_after_learning():
    model = make_model().eval()
    with torch.no_grad():
        model.sign_delta[-1].bias.fill_(100)
        model.road_delta[-1].bias.fill_(-100)
    data = batch();data['crop_mask'].zero_();data['road'][:,-2]=0
    with torch.no_grad():
        actual = model.forward_cached(**data)
    torch.testing.assert_close(actual,data['base_logits'],atol=0,rtol=0)
    assert torch.isfinite(actual).all()


def test_padded_crop_values_do_not_change_predictions():
    model = make_model().eval()
    with torch.no_grad():
        model.sign_delta[-1].weight.normal_(0,.01)
    data = batch();data['road'][:,-2]=1
    with torch.no_grad():
        a = model.forward_cached(**data)
        data['crops'][0,1].fill_(1e6)
        data['quality'][0,1].fill_(1e6)
        b = model.forward_cached(**data)
    torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_fixed_and_adaptive_gate_controls_start_identically():
    adaptive = make_model(gate_mode='adaptive').eval()
    fixed = make_model(gate_mode='fixed').eval()
    with torch.no_grad():
        adaptive.sign_delta[-1].weight.normal_(0,.01)
        adaptive.road_delta[-1].weight.normal_(0,.01)
    fixed.load_state_dict(adaptive.state_dict())
    data = batch();data['road'][:,-2]=1
    with torch.no_grad():
        a = adaptive.forward_cached(**data)
        b = fixed.forward_cached(**data)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)


def test_disabled_sign_branch_never_opens_raw_image(tmp_path):
    frozen=tmp_path/'frozen';frozen.mkdir()
    np.save(frozen/'scene_features.npy',np.ones((1,1280),np.float32))
    np.save(frozen/'baseline_logits.npy',np.ones((1,7),np.float32))
    atomic_json(frozen/'paths.json',['missing.jpg'])
    cache=tmp_path/'features.npz'
    np.savez(cache,boxes=np.ones((1,2,4),np.float32),scores=np.ones((1,2),np.float32),
             road=np.zeros((1,29),np.float32),paths=np.array(['missing.jpg']))
    rows=[{'relative_path':'missing.jpg','label_id':'0'}]
    dataset=ResidualDataset(tmp_path,rows,cache,frozen,use_signs=False)
    result=dataset[0]
    assert result['base_logits'].shape==(7,)
    assert result['crops'].abs().sum()==0


def test_quality_and_crop_preprocessing_is_shared_by_training_and_inference():
    image=Image.new('RGB',(200,100),(200,60,40))
    boxes=np.array([[.2,.2,.4,.6],[0,0,0,0]],np.float32)
    scores=np.array([.8,0.],np.float32)
    a,mask,q=prepare_sign_inputs(image,boxes,scores,64)
    b,mask_b,q_b=prepare_sign_inputs(image,boxes,scores,64)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    torch.testing.assert_close(q,q_b,atol=0,rtol=0)
    assert mask.tolist()==mask_b.tolist()==[True,False]
    assert q[0,0].item()==pytest.approx(.8)
    assert q[0,1].item()==pytest.approx(40/64)
    assert q[1].abs().sum()==0 and a[1].abs().sum()==0


def test_baseline_guard_detects_buffer_mutations():
    model=make_model()
    with torch.no_grad():
        model.baseline.features[0][1].running_mean.add_(.001)
    with pytest.raises(RuntimeError,match='Frozen baseline'):
        model.assert_baseline_unchanged()
