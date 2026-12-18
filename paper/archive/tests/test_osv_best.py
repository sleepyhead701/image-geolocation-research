import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
import torch
from transformers import CLIPVisionConfig,CLIPVisionModelWithProjection

from geobaseline.io import file_sha256
from geobaseline.preprocessing import FILL
from geofusion.external_geometry import prepared_image
from geofusion.foundation_train import CountryHead
from geofusion.osv_best_views import scene_pixels,dense_features,FOOTER_FRACTION
from geofusion.osv_best_train import validate_disjoint,own_checkpoint,variant_rankings
from geofusion.streetclip_xai_regions import valid_patch_mask

torch.set_num_threads(1)


class Pixels:
    image_mean=(0.,0.,0.)
    def __call__(self,images,**kwargs):
        self.seen=[image.copy() for image in images]
        return {'pixel_values':torch.from_numpy(np.stack([np.asarray(im).transpose(2,0,1).copy()/255.
            for im in images])).float()}


def test_osv_keeps_scene_corners_and_only_redacts_footer_and_letterbox():
    raw=Image.new('RGB',(672,294),(210,30,40));image=prepared_image(raw,ui_masks=False)
    processor=Pixels();scene_pixels([image],processor,torch.device('cpu'))
    actual=processor.seen[0]
    assert actual.getpixel((640,15))==(210,30,40)  # GeoGuessr score-panel location.
    assert actual.getpixel((650,250))==(210,30,40)  # GeoGuessr minimap location.
    assert actual.getpixel((400,290))==FILL
    valid=valid_patch_mask((672,294),(21,48),ui_masks=False,footer_fraction=FOOTER_FRACTION)
    assert valid[1,46] and not valid[-1].any()
    assert not valid_patch_mask((672,294),(21,48))[1,46]
    letterbox=valid_patch_mask((672,100),(21,48),ui_masks=False,footer_fraction=FOOTER_FRACTION)
    assert not letterbox[0].any() and not letterbox[-1].any()


def test_actual_osv_xai_dense_forward_is_unchanged_and_never_updates_weights():
    torch.manual_seed(406)
    config=CLIPVisionConfig(hidden_size=16,intermediate_size=32,projection_dim=8,
        num_hidden_layers=2,num_attention_heads=2,image_size=28,patch_size=14)
    model=CLIPVisionModelWithProjection(config).eval().requires_grad_(False)
    head=CountryHead(8,6).eval().requires_grad_(False)
    original={key:value.clone() for key,value in model.state_dict().items()}
    image=prepared_image(Image.new('RGB',(100,50),(80,130,170)),ui_masks=False)
    result=dense_features([image],model,Pixels(),head,torch.device('cpu'))
    for name in ('uniform_dense','xai_dense'):
        assert result[name].shape==(1,1,8)
        np.testing.assert_allclose(np.linalg.norm(result[name],axis=-1),1,atol=1e-5)
    for key,value in model.state_dict().items():torch.testing.assert_close(value,original[key],rtol=0,atol=0)
    assert all(p.grad is None for p in (*model.parameters(),*head.parameters()))
    assert not model.vision_model.encoder.layers[-1].layer_norm1._forward_hooks


def test_foreign_geoguessr_weights_are_rejected_before_loading(tmp_path):
    own=tmp_path/'new_osv';own.mkdir();foreign=tmp_path/'geoguessr.pt';foreign.write_bytes(b'never unpickle me')
    with pytest.raises(ValueError,match='Only newly trained OSV'):own_checkpoint(foreign,own)
    torch.save({'seed':406},own/'checkpoint.pt')
    assert own_checkpoint(own/'checkpoint.pt',own)=={'seed':406}


def test_train_validation_and_test_ids_are_disjoint_even_with_different_prefixes():
    rows=[{'split':'train','relative_path':'osv_train/a.jpg'},
        {'split':'train','relative_path':'osv_train/b.jpg'},
        {'split':'val','relative_path':'osv_train/c.jpg'}]
    test=[{'relative_path':'nested/d.jpg'}];sizes={'train':2,'val':1,'test':1}
    validate_disjoint(rows,test,sizes)
    with pytest.raises(ValueError,match='crosses'):validate_disjoint(rows,[{'relative_path':'other/a.jpg'}],sizes)
    with pytest.raises(ValueError,match='uniqueness'):validate_disjoint([rows[0],rows[0],rows[2]],test,sizes)


def test_every_dense_variant_keeps_original_global_top5_candidates():
    z=torch.tensor([[6.,5.,4.,3.,2.,1.]])
    class Fixed:
        def __init__(self,last):self.last=last
        def __call__(self,x):return torch.tensor([[0.,0.,0.,0.,self.last,99999.]]).expand(len(x),-1)
    crops=torch.ones(1,4,3);dense={name:torch.ones(1,1,3) for name in ('uniform_dense','xai_dense')}
    heads={name:Fixed(50.) for name in dense}
    result=variant_rankings(z,crops,Fixed(0.),{'weight':.5},dense,heads,
        {name:{'weight':1.} for name in dense})
    assert result['xai_dense'][0][0,0]==4
    for ids,_ in result.values():assert set(ids[0].tolist())=={0,1,2,3,4}


def test_dense_cache_resume_commits_both_feature_arrays_and_rejects_other_plan(tmp_path,monkeypatch):
    import geofusion.osv_best_cache as cache
    data=tmp_path/'osv_train';data.mkdir();rows=[]
    for i in range(5):
        path=data/f'{i}.png';Image.new('RGB',(30,20),(i+20,80,120)).save(path)
        rows.append({'relative_path':'osv_train/'+path.name,'sha256':file_sha256(path)})
    def fake(images,*args):return {name:np.tile(np.array([1.,0.,0.],dtype='float32'),(len(images),1,1)) for name in cache.KEYS}
    old=np.tile(np.array([1.,0.,0.],dtype='float32'),(5,1))
    common=(tmp_path,rows,None,None,None,torch.device('cpu'),{'seed':406},old)
    monkeypatch.setattr(cache,'dense_features',fake)
    cache.build_dense_cache(tmp_path/'full',*common,batch_size=2,workers=0)
    calls=0
    def interrupted(*args):
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('interrupted')
        return fake(*args)
    monkeypatch.setattr(cache,'dense_features',interrupted)
    with pytest.raises(RuntimeError):cache.build_dense_cache(tmp_path/'resumed',*common,batch_size=2,workers=0)
    assert json.loads((tmp_path/'resumed/progress.json').read_text())['completed']==2
    monkeypatch.setattr(cache,'dense_features',fake)
    cache.build_dense_cache(tmp_path/'resumed',*common,batch_size=2,workers=0)
    for name in cache.KEYS:
        np.testing.assert_array_equal(np.load(tmp_path/'full'/(name+'.npy')),np.load(tmp_path/'resumed'/(name+'.npy')))
    changed=(*common[:6],{'seed':407},old)
    with pytest.raises(ValueError,match='specification changed'):
        cache.build_dense_cache(tmp_path/'resumed',*changed,batch_size=2,workers=0)


def test_osv_global_training_uses_custom_encoder_for_train_and_validation(tmp_path,monkeypatch):
    import geofusion.osv_adapt as task
    from geofusion.streetclip_adapt import LoRALinear
    data=tmp_path/'osv_train';data.mkdir();rows=[]
    for i in range(8):
        path=data/f'{i}.png';Image.new('RGB',(30,20),(i+20,80,120)).save(path)
        rows.append({'relative_path':'osv_train/'+path.name,'sha256':file_sha256(path),
            'split':'train' if i<6 else 'val','label_id':i%2})
    def forbidden(*args):raise AssertionError('Legacy GeoGuessr masking must never be used')
    monkeypatch.setattr(task,'encode_train',forbidden)
    calls=[]
    def encoder(images,model,*args):
        calls.append(len(images))
        return torch.nn.functional.normalize(model(torch.ones(len(images),4)),dim=1)
    model=LoRALinear(torch.nn.Linear(4,4),rank=2,alpha=4);head=CountryHead(4,2)
    result=task.train_global(tmp_path/'training',406,model,head,None,tmp_path,rows,['a','b'],
        [{'train':3,'unique_images':4}]*2,torch.device('cpu'),{'custom_osv_views':True},
        config=dict(task.GLOBAL,epochs=1,patience=2,micro_batch=2,effective_batch=4,workers=0),encode_fn=encoder)
    assert result['selected_epoch'] in (0,1) and len(calls)>=5
