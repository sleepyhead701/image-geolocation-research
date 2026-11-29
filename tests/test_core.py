import copy
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from geobaseline.metrics import summarize
from geofusion.foundation_train import CountryHead, classifier_loss
from geofusion.global_train import train_global
from geofusion.streetclip_adapt import LoRALinear
from geofusion.train import verify_split


def test_fixed_split_hashes_coverage_and_visual_group_independence():
    labels, rows, support, summary = verify_split(Path(__file__).resolve().parents[1]/'metadata/split')
    assert len(labels)==124 and len(rows)==49996
    assert summary['class_coverage']=={'train':124,'val':106,'test':111}
    groups={}
    for row in rows:
        assert groups.setdefault(row['group_id'],row['split'])==row['split']
    assert all(int(s['train'])>0 for s in support)
    assert sum(int(s['test']) for s in support)==7504


def test_macro_f1_uses_supported_labels_and_full_matrix_for_rare_class():
    cm=np.array([[1,1,0],[1,7,0],[0,0,0]])
    support=[{'train':2,'unique_images':3},{'train':8,'unique_images':80},
             {'train':1,'unique_images':1}]
    m,rows=summarize(cm,[1,7,0],[1,7,0],0.,['rare','common','train_only'],support)
    assert m['evaluated_labels']==2
    assert m['macro_f1_supported']==pytest.approx((.5+.875)/2)
    assert m['cohorts_by_unique_image_count']['1-19']['macro_f1_supported']==pytest.approx(.5)
    assert rows[2]['f1'] is None


def test_train_logit_adjustment_and_raw_inference_logits():
    logits=torch.tensor([[2.,-1.],[.1,1.]],requires_grad=True)
    y=torch.tensor([0,1]);counts=torch.tensor([90.,10.])
    before=logits.detach().clone()
    actual=classifier_loss(logits,y,'logit_adjusted',counts,.5)
    expected=torch.nn.functional.cross_entropy(logits+.5*(counts/counts.sum()).log(),y)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(logits.detach(),before)
    with pytest.raises(ValueError):
        classifier_loss(logits,y,'logit_adjusted',[1,0],.5)


def test_zero_initialized_lora_preserves_base_and_gets_gradients():
    torch.manual_seed(406)
    base=torch.nn.Linear(8,8)
    layer=LoRALinear(copy.deepcopy(base),rank=2,alpha=4)
    x=torch.randn(3,8)
    torch.testing.assert_close(layer(x),base(x),rtol=0,atol=0)
    layer(x).square().sum().backward()
    assert layer.lora_b.weight.grad.abs().sum()>0
    assert layer.base.weight.grad is None


def test_lora_global_training_resumes_at_optimizer_boundary(tmp_path,monkeypatch):
    import geofusion.global_train as task
    torch.set_num_threads(1);torch.manual_seed(7)
    rows=[];labels=[str(i) for i in range(6)]
    for split in ('train','val'):
        for i in range(12 if split=='train' else 6):
            label=i%6;name=f'{split}_{i}.png';path=tmp_path/name
            Image.new('RGB',(8,8),(20+label*30,40+label*20,100-label*10)).save(path)
            from geobaseline.io import file_sha256
            rows.append({'relative_path':name,'sha256':file_sha256(path),'label_id':str(label),
                         'label':str(label),'split':split})
    support=[{'train':2,'unique_images':3} for _ in labels]
    model=torch.nn.Sequential(LoRALinear(torch.nn.Linear(3,8),rank=2,alpha=4))
    head=CountryHead(8,6)
    config={'epochs':2,'patience':3,'micro_batch':4,'effective_batch':8,
            'workers':0,'lr_head':.001,'lr_lora':.001,'tau':.5,'checkpoint_steps':1}
    def encode(images,network,processor,device,size):
        x=torch.tensor([list(image.getpixel((0,0))) for image in images],dtype=torch.float32)/255
        return torch.nn.functional.normalize(network(x),dim=1)
    def run(directory):
        return train_global(directory,406,copy.deepcopy(model),copy.deepcopy(head),None,tmp_path,
                            rows,labels,support,torch.device('cpu'),{'fixture':'global-lora'},config,
                            encode_fn=encode)
    run(tmp_path/'full')
    save=task.save_checkpoint
    def interrupt(path,state):
        save(path,state)
        if Path(path).name=='last.pt' and state['epoch']==1 and state['offset']==8:
            raise RuntimeError('optimizer boundary interruption')
    monkeypatch.setattr(task,'save_checkpoint',interrupt)
    with pytest.raises(RuntimeError,match='optimizer boundary'):
        run(tmp_path/'resumed')
    monkeypatch.setattr(task,'save_checkpoint',save)
    run(tmp_path/'resumed')
    a=torch.load(tmp_path/'full/last.pt',weights_only=True)
    b=torch.load(tmp_path/'resumed/last.pt',weights_only=True)
    for key in a['head']:torch.testing.assert_close(a['head'][key],b['head'][key],rtol=0,atol=0)
    for key in a['adapters']:torch.testing.assert_close(a['adapters'][key],b['adapters'][key],rtol=0,atol=0)
