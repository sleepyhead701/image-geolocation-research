from pathlib import Path
import json

import numpy as np
from PIL import Image
import pytest
import torch

import geofusion.streetclip_lora_rerank as task
from geofusion.foundation_train import CountryHead
from geofusion.streetclip_views import overlapping_tiles
from geobaseline.preprocessing import mask_interface
from geobaseline.io import file_sha256

torch.set_num_threads(1)


def test_candidate_pool_and_top5_are_fixed_even_with_extreme_outside_score():
    global_logits=torch.tensor([[6.,5.,4.,3.,2.,1.]])
    local=torch.tensor([[0.,0.,0.,0.,20.,999.]])
    before,_=task.rerank(global_logits,None,0.)
    after,_=task.rerank(global_logits,local,1.)
    assert int(after[0,0])==4
    assert 5 not in after.tolist()[0]
    assert torch.equal(before.sort(1).values,after.sort(1).values)
    identical,_=task.rerank(global_logits,local,0.)
    assert torch.equal(before,identical)


def test_classwise_pooling_allows_different_crops_for_different_candidates():
    crops=torch.tensor([[[10.,0.],[0.,10.]]])
    actual=task.local_scores(torch.nn.Identity(),crops,'classwise')
    expected=torch.tensor([[np.log((np.exp(10)+1)/2)]*2],dtype=torch.float32)
    torch.testing.assert_close(actual,expected)


def test_e2_masks_ui_in_the_original_frame_only(monkeypatch):
    import geofusion.streetclip_views as views
    pixels=np.arange(60*30*3,dtype=np.uint8).reshape(30,60,3)
    image=Image.fromarray(pixels)
    expected=overlapping_tiles(mask_interface(image))
    captured=[]
    def capture(images,*args):
        captured.extend(images)
        return torch.nn.functional.normalize(torch.ones(len(images),3),dim=1)
    monkeypatch.setattr(views,'clip_views',capture)
    task.encode_e2_tiles([image],None,None,torch.device('cpu'))
    assert len(captured)==4
    for a,b in zip(captured,expected):np.testing.assert_array_equal(np.array(a),np.array(b))
    assert not np.array_equal(np.array(expected[0]),np.array(mask_interface(expected[0])))


def test_local_training_resume_matches_uninterrupted(tmp_path,monkeypatch):
    torch.manual_seed(7)
    labels=[str(i) for i in range(6)]
    support=[{'label':str(i),'train':'4','unique_images':'30'} for i in range(6)]
    x=torch.nn.functional.normalize(torch.randn(24,4,8),dim=-1)
    y=torch.arange(24)%6;base=torch.randn(24,6)
    config=dict(task.CONFIG,epochs=3,batch_size=8)
    args=(406,(x,y,base),(x[:12],y[:12],base[:12]),labels,support,torch.device('cpu'),{'checkpoint':'verified'})
    full=task.fit_reranker(tmp_path/'full',*args,config=config)
    save=task.save_checkpoint
    def interrupted(path,state):
        save(path,state)
        if Path(path).name=='last.pt' and state['epoch']==1:raise RuntimeError('simulated interruption')
    monkeypatch.setattr(task,'save_checkpoint',interrupted)
    with pytest.raises(RuntimeError,match='simulated interruption'):
        task.fit_reranker(tmp_path/'resumed',*args,config=config)
    monkeypatch.setattr(task,'save_checkpoint',save)
    resumed=task.fit_reranker(tmp_path/'resumed',*args,config=config)
    assert (full['epoch'],full['weight'],full['val_macro_f1'])==(resumed['epoch'],resumed['weight'],resumed['val_macro_f1'])
    a=torch.load(tmp_path/'full/last.pt',weights_only=True)
    b=torch.load(tmp_path/'resumed/last.pt',weights_only=True)
    for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
    assert a['history']==b['history']


def test_paired_feature_cache_resume_is_exact_and_rejects_changed_checkpoint(tmp_path,monkeypatch):
    data=tmp_path/'images';data.mkdir()
    rows=[]
    for i in range(6):
        path=data/f'{i}.png';Image.new('RGB',(8,4),(i+1,10,30)).save(path)
        rows.append({'relative_path':path.name,'sha256':file_sha256(path)})
    def global_encode(images,*args):
        x=torch.tensor([[im.getpixel((0,0))[0],1.,0.] for im in images])
        return torch.nn.functional.normalize(x,dim=1)
    def crop_encode(images,*args):return global_encode(images).unsqueeze(1).repeat(1,4,1)
    monkeypatch.setattr(task,'encode_train',global_encode)
    monkeypatch.setattr(task,'encode_e2_tiles',crop_encode)
    spec={'seed':406,'checkpoint_sha256':'exact-adapter-weights'}
    args=(rows,data,None,None,torch.device('cpu'),spec)
    task.build_cache(tmp_path/'full',*args,workers=0,batch_size=2)
    calls=0
    def fail_crops(images,*args):
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('simulated feature interruption')
        return crop_encode(images)
    monkeypatch.setattr(task,'encode_e2_tiles',fail_crops)
    with pytest.raises(RuntimeError,match='simulated feature interruption'):
        task.build_cache(tmp_path/'resumed',*args,workers=0,batch_size=2)
    assert json.loads((tmp_path/'resumed/progress.json').read_text())['completed']==2
    monkeypatch.setattr(task,'encode_e2_tiles',crop_encode)
    task.build_cache(tmp_path/'resumed',*args,workers=0,batch_size=2)
    for name in ('global.npy','crops.npy'):
        np.testing.assert_array_equal(np.load(tmp_path/'full'/name),np.load(tmp_path/'resumed'/name))
    with pytest.raises(ValueError,match='specification changed'):
        task.build_cache(tmp_path/'resumed',rows,data,None,None,torch.device('cpu'),
                         dict(spec,checkpoint_sha256='other-adapter'),workers=0,batch_size=2)
