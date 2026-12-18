"""Long-tail objective, preprocessing, evaluation and interrupted-run invariants."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from geofusion import foundation_train as training
from geofusion.foundation_backbones import MODELS,prepare_inputs
from geofusion.foundation_suite import DEFAULT_CONFIG
from geofusion.residual_cache import atomic_json


def test_logit_adjustment_sign_and_no_adjustment_at_inference():
    logits=torch.tensor([[2.,-1.],[0.,0.]],requires_grad=True)
    targets=torch.tensor([0,1])
    plain=F.cross_entropy(logits,targets)
    torch.testing.assert_close(training.classifier_loss(logits,targets,'logit_adjusted',[9,1],0),plain)
    torch.testing.assert_close(training.classifier_loss(logits,targets,'logit_adjusted',[3,3]),plain)
    rare_loss=training.classifier_loss(torch.zeros(1,2),torch.tensor([1]),'logit_adjusted',[9,1])
    assert rare_loss.item()==pytest.approx(-np.log(.1))
    with pytest.raises(ValueError,match='train support'):
        training.classifier_loss(logits,targets,'logit_adjusted',[1,0])
    rare_loss=training.classifier_loss(logits,targets,'logit_adjusted',[9,1])
    rare_loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_sqrt_weighting_has_bounded_ratio_and_natural_mean_one():
    counts=[10000,100,1];weights=training.class_weights(counts)
    assert float(weights.max()/weights.min())==pytest.approx(10)
    assert float((weights*torch.tensor(counts)).sum()/sum(counts))==pytest.approx(1)
    x=torch.tensor([[1.,2.,3.],[3.,2.,1.]])
    y=torch.tensor([0,2])
    expected=(F.cross_entropy(x,y,reduction='none')*weights[y]).mean()
    torch.testing.assert_close(training.classifier_loss(x,y,'weighted',counts),expected)


def test_cosine_head_competes_over_all_124_labels_and_is_scale_invariant():
    head=training.CountryHead(8,124,'cosine')
    x=torch.randn(3,8)
    torch.testing.assert_close(head(x),head(10*x))
    assert head(x).shape==(3,124)
    head(x).sum().backward()
    assert head.linear.weight.grad is not None


class Processor:
    image_mean=[.5,.5,.5]
    def __call__(self,**kwargs):self.kwargs=kwargs;return kwargs


def test_native_preprocessing_keeps_scene_edges_and_disables_center_crop():
    image=Image.new('RGB',(400,100),(220,70,40));p=Processor()
    result=prepare_inputs('streetclip',[image],p)
    canvas=result['images'][0]
    assert canvas.size==(336,336)
    assert canvas.getpixel((0,168))==(220,70,40)
    assert canvas.getpixel((335,168))==(220,70,40)
    assert canvas.getpixel((0,0))==(128,128,128)
    assert result['do_center_crop'] is False and result['do_resize'] is False
    result=prepare_inputs('siglip2',[image],p)
    assert result['max_num_patches']==512 and result['images'][0].size==(400,100)


def test_dinov2_is_explicitly_distinguished_from_gated_dinov3():
    assert MODELS['dinov2']['repo']=='facebook/dinov2-base'
    assert MODELS['dinov3']['repo']=='facebook/dinov3-vitb16-pretrain-lvd1689m'
    assert MODELS['dinov2']['revision']!=MODELS['dinov3']['revision']
    assert MODELS['dinov2']['canvas_size']%14==0
    config=json.loads((Path(__file__).resolve().parents[1]/'configs/foundation_v3.json').read_text())
    assert config['encoders']==['siglip2','streetclip','dinov2']


def support124():
    return [{'train':1,'unique_images':3} for _ in range(124)]


def test_metrics_keep_unsupported_classes_null_but_count_their_false_predictions():
    labels=[f'country_{i}' for i in range(124)]
    x=torch.zeros(3,124);x[0,0]=10;x[1,2]=10;x[2,123]=10
    y=torch.tensor([0,1,1])
    metrics,pc,cm,pred=training.evaluate_head(torch.nn.Identity(),x,y,labels,support124(),True)
    assert cm.sum()==3 and cm[1,123]==1 and len(pred)==3
    assert metrics['num_output_labels']==124 and metrics['evaluated_labels']==2
    assert metrics['top1_accuracy']==pytest.approx(1/3)
    assert metrics['macro_f1_supported']==pytest.approx(.5)
    assert pc[123]['f1'] is None and pc[123]['predicted_count']==1


def test_interrupted_head_resumes_identically_and_exports_all_labels(tmp_path,monkeypatch):
    torch.set_num_threads(2)
    labels=[f'country_{i}' for i in range(124)];rows=[]
    for split,n in [('train',124),('val',4),('test',4)]:
        for i in range(n):
            rows.append({'relative_path':f'{split}/{i}.jpg','split':split,
                         'label_id':str(i),'label':labels[i]})
    cache=tmp_path/'features';cache.mkdir()
    np.save(cache/'features.npy',np.random.default_rng(406).normal(size=(len(rows),12)).astype('float32'))
    atomic_json(cache/'paths.json',[r['relative_path'] for r in rows])
    config={**DEFAULT_CONFIG,'epochs':3,'patience':3,'batch_size':64}
    kwargs=dict(encoder='siglip2',head=training.HEADS[3],seed=406,config=config,cache=cache,
        cache_meta={'fingerprint':'synthetic-test'},labels=labels,rows=rows,support=support124(),
        summary={'manifest_sha256':'synthetic-manifest'},device=torch.device('cpu'),smoke=True)
    original=training.save_checkpoint
    def interrupt_after_first_last(path,state):
        original(path,state)
        if Path(path).name=='last.pt' and state['epoch']==0:raise RuntimeError('Simulated interruption')
    monkeypatch.setattr(training,'save_checkpoint',interrupt_after_first_last)
    with pytest.raises(RuntimeError,match='Simulated'):
        training.train_head(**kwargs,output=tmp_path/'resumed')
    monkeypatch.setattr(training,'save_checkpoint',original)
    resumed=training.train_head(**kwargs,output=tmp_path/'resumed')
    fresh=training.train_head(**kwargs,output=tmp_path/'fresh')
    a=torch.load(tmp_path/'resumed/last.pt',weights_only=True)
    b=torch.load(tmp_path/'fresh/last.pt',weights_only=True)
    for name in a['model']:torch.testing.assert_close(a['model'][name],b['model'][name],rtol=0,atol=0)
    assert resumed['macro_f1_supported']==fresh['macro_f1_supported']
    assert training.train_head(**kwargs,output=tmp_path/'resumed')==resumed
    metrics=training.test_head(directory=tmp_path/'resumed',cache=cache,labels=labels,rows=rows,
                              support=support124(),device=torch.device('cpu'),smoke=True)
    assert metrics['samples']==4 and metrics['num_output_labels']==124
    assert metrics['smoke_run'] and metrics['partial_evaluation']
    assert (tmp_path/'resumed/test/per_class.csv').read_text().count('\n')==125
    with pytest.raises(ValueError,match='provenance changed'):
        training.train_head(**{**kwargs,'seed':407},output=tmp_path/'resumed')
