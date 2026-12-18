import json
import numpy as np
from PIL import Image
import pytest
import torch

from geobaseline.io import file_sha256
from geofusion.foundation_train import CountryHead
from geofusion.fulltrain_dense_features import dense_readout,build_cache
from geofusion.streetclip_xai_regions import candidate_maps
from geofusion.fulltrain_dense_study import validation_choice

torch.set_num_threads(1)


def tiny_model():
    from transformers import CLIPVisionConfig,CLIPVisionModelWithProjection
    torch.manual_seed(406)
    model=CLIPVisionModelWithProjection(CLIPVisionConfig(hidden_size=32,intermediate_size=64,
        projection_dim=16,num_hidden_layers=2,num_attention_heads=4,image_size=28,patch_size=14))
    # A nonzero materialized update exercises the same encoder form as full-train.
    from geofusion.lt_soups_math import apply_deltas
    name='vision_model.encoder.layers.1.self_attn.q_proj.weight'
    apply_deltas(model,{name:torch.randn_like(dict(model.named_parameters())[name])*.002})
    return model,CountryHead(16,6).eval().requires_grad_(False)


def test_dense_only_modes_match_original_readout_on_merged_encoder(monkeypatch):
    model,head=tiny_model();pixels=torch.randn(2,3,28,56)
    with torch.inference_mode():
        feature=torch.nn.functional.normalize(model(pixel_values=pixels,interpolate_pos_encoding=True).image_embeds.float(),dim=1)
        candidates=head(feature).topk(5,1).indices
    candidates=candidates.clone()
    expected=candidate_maps(model,head,pixels,candidates,[(140,70),(160,60)])
    weights={k:v.clone() for k,v in model.state_dict().items()}
    actual=dense_readout(model,head,pixels,candidates,[(140,70),(160,60)],'xai_dense')
    np.testing.assert_allclose(actual['dense'],expected['xai_dense'],rtol=1e-6,atol=1e-7)
    def reject(*a,**k):raise AssertionError('Uniform mode must not run a backward pass')
    monkeypatch.setattr(torch.autograd,'grad',reject)
    actual=dense_readout(model,head,pixels,candidates,[(140,70),(160,60)],'uniform_dense')
    np.testing.assert_allclose(actual['dense'],expected['uniform_dense'],rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(actual['global'],feature.numpy(),rtol=0,atol=0)
    for name,value in model.state_dict().items():torch.testing.assert_close(value,weights[name],rtol=0,atol=0)
    assert all(p.grad is None for p in (*model.parameters(),*head.parameters()))


def test_uniform_extraction_does_not_require_or_use_candidate_targets():
    model,head=tiny_model();pixels=torch.randn(1,3,28,56)
    a=dense_readout(model,head,pixels,torch.tensor([[0,1,2,3,4]]),[(140,70)],'uniform_dense')
    b=dense_readout(model,head,pixels,torch.tensor([[1,2,3,4,5]]),[(140,70)],'uniform_dense')
    np.testing.assert_array_equal(a['dense'],b['dense'])
    head.requires_grad_(True)
    with pytest.raises(ValueError,match='Freeze'):dense_readout(model,head,pixels,None,[(140,70)],'uniform_dense')


def test_dense_cache_resumes_without_labels_and_rejects_corruption(tmp_path,monkeypatch):
    import geofusion.fulltrain_dense_features as task
    images=tmp_path/'images';images.mkdir()
    records=[]
    for i in range(5):
        p=images/f'{i}.png';Image.new('RGB',(50,30),(i+1,10,30)).save(p)
        records.append({'relative_path':p.name,'sha256':file_sha256(p),'label':'must_not_enter_attribution','label_id':123})
    gx=np.tile(np.array([1.,0.,0.],dtype=np.float32),(5,1));head=CountryHead(3,6).eval().requires_grad_(False)
    calls=[]
    class CheckedImages(task.RawImages):
        def __init__(self,root,rows):
            assert all(set(r)=={'relative_path','sha256'} for r in rows)
            super().__init__(root,rows)
    monkeypatch.setattr(task,'RawImages',CheckedImages)
    def fake(images,*args):
        calls.append(len(images))
        if len(calls)==2:raise RuntimeError('interrupted')
        return {'global':gx[:len(images)],'dense':gx[:len(images),None]}
    monkeypatch.setattr(task,'encode_batch',fake)
    spec={'seed':406,'split':'train','mode':'uniform_dense'}
    with pytest.raises(RuntimeError,match='interrupted'):
        build_cache(tmp_path/'cache',records,images,None,None,head,torch.device('cpu'),spec,gx,batch_size=2,workers=0)
    assert json.loads((tmp_path/'cache/progress.json').read_text())['completed']==2
    monkeypatch.setattr(task,'encode_batch',lambda im,*a:{'global':gx[:len(im)],'dense':gx[:len(im),None]})
    build_cache(tmp_path/'cache',records,images,None,None,head,torch.device('cpu'),spec,gx,batch_size=2,workers=0)
    np.testing.assert_array_equal(np.load(tmp_path/'cache/dense.npy'),gx[:,None])
    with pytest.raises(ValueError,match='specification changed'):
        build_cache(tmp_path/'cache',records,images,None,None,head,torch.device('cpu'),dict(spec,seed=407),gx,workers=0)
    damaged=np.load(tmp_path/'cache/dense.npy',mmap_mode='r+');damaged[0,0,0]=.5;damaged.flush()
    with pytest.raises(ValueError,match='checksum changed'):
        build_cache(tmp_path/'cache',records,images,None,None,head,torch.device('cpu'),spec,gx,workers=0)


def test_joint_choice_is_validation_only_requires_three_seeds_and_keeps_baseline_ties():
    groups={name:[{'seed':s,'val_macro_f1':.65,'val_top1':.87,'test_macro_f1':.99 if name.endswith('xai_dense') else 0}
                  for s in (406,407,408)] for name in ['baseline_fulltrain6529','fulltrain_uniform_dense','fulltrain_xai_dense']}
    assert validation_choice(groups)['chosen_variant']=='baseline_fulltrain6529'
    for row in groups['fulltrain_uniform_dense']:row['val_macro_f1']=.66
    assert validation_choice(groups)['chosen_variant']=='fulltrain_uniform_dense'
    groups['fulltrain_xai_dense'].pop()
    with pytest.raises(ValueError,match='all three'):validation_choice(groups)
