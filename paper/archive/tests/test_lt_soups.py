import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel,get_ema_avg_fn

from geobaseline.io import file_sha256,load_json
from geofusion.foundation_train import CountryHead,classifier_loss
from geofusion import lt_soups_math as weights
from geofusion import lt_soups_sampling as sampling
from geofusion import lt_soups_train as training
from geofusion.streetclip_adapt import LoRALinear,attach_lora,adapted_state


torch.set_num_threads(1)


def test_ema_matches_official_pytorch_and_restores_after_error():
    torch.manual_seed(1)
    model=nn.Linear(3,2)
    parameters=dict(model.named_parameters())
    ours=weights.ParameterEMA(parameters,.99)
    official=AveragedModel(model,avg_fn=get_ema_avg_fn(.99))
    for _ in range(4):
        with torch.no_grad():
            for value in model.parameters():value.add_(torch.randn_like(value))
        ours.update(parameters);official.update_parameters(model)
    for name,value in official.module.named_parameters():
        torch.testing.assert_close(ours.shadow[name],value)
    before=copy.deepcopy(model.state_dict())
    with pytest.raises(RuntimeError):
        with ours.apply(parameters):
            for name,value in parameters.items():torch.testing.assert_close(value,ours.shadow[name])
            raise RuntimeError('validation failed')
    for name,value in model.state_dict().items():torch.testing.assert_close(value,before[name],atol=0,rtol=0)
    resumed=weights.ParameterEMA(parameters,.99)
    resumed.load_state_dict(ours.state_dict())
    resumed.update(parameters);ours.update(parameters)
    for name in parameters:torch.testing.assert_close(resumed.shadow[name],ours.shadow[name],atol=0,rtol=0)


def test_lora_merge_matches_real_hf_vision_and_soup_avoids_cross_terms():
    from transformers import CLIPVisionConfig,CLIPVisionModelWithProjection
    torch.manual_seed(2)
    cfg=CLIPVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,image_size=28,patch_size=14,projection_dim=8)
    pretrained=CLIPVisionModelWithProjection(cfg).eval()
    lora={'rank':2,'alpha':4,'last_blocks':2}
    branches=[];deltas=[]
    pixels=torch.randn(2,3,28,28)
    for index in range(2):
        model=copy.deepcopy(pretrained)
        params=attach_lora(model,lora)
        with torch.no_grad():
            for name,value in params.items():value.add_(torch.randn_like(value)*.1)
        delta=weights.lora_deltas(adapted_state(model),lora)
        merged=weights.apply_deltas(copy.deepcopy(pretrained),delta)
        torch.testing.assert_close(model(pixels).image_embeds,merged(pixels).image_embeds,atol=1e-6,rtol=1e-5)
        assert all(not p.requires_grad for p in merged.parameters())
        assert not any(isinstance(m,LoRALinear) for m in merged.modules())
        with pytest.raises(ValueError,match='pristine'):weights.apply_deltas(merged,delta)
        branches.append(adapted_state(model));deltas.append(delta)
    mean=weights.average_states(deltas)
    incorrect=weights.lora_deltas(weights.average_states(branches),lora)
    assert any(not torch.allclose(mean[key],incorrect[key]) for key in mean)
    anchor={key:torch.zeros_like(value) for key,value in mean.items()}
    merged=weights.recursive_average(anchor,deltas,.7)
    for name in merged:torch.testing.assert_close(merged[name],.7*.3*deltas[0][name]+.3*deltas[1][name])


def test_logit_adjustment_matches_official_loss_and_uses_supplied_subset_prior():
    torch.manual_seed(3)
    logits=torch.randn(5,3,requires_grad=True);target=torch.tensor([0,1,2,1,2])
    counts=torch.tensor([64,3,1])
    actual=classifier_loss(logits,target,'logit_adjusted',counts,1.)
    expected=F.cross_entropy(logits+torch.log(counts/counts.sum()),target)
    torch.testing.assert_close(actual,expected)
    assert not torch.allclose(actual,classifier_loss(logits,target,'logit_adjusted',[8407,3,1],1.))


def test_kmeans_selects_real_distinct_representatives_of_separated_scenes():
    rng=np.random.default_rng(4)
    centers=np.eye(3,6,dtype=np.float32)
    x=np.concatenate([c+rng.normal(0,.01,(25,6)).astype('float32') for c in centers])
    cfg={'n_init':3,'max_iter':40,'minibatch_threshold':2048,'batch_size':128}
    chosen,meta=sampling.representatives(x,3,406,cfg)
    assert len(set(chosen))==3 and set(chosen//25)=={0,1,2}
    assert meta['occupied_clusters']==3
    np.testing.assert_array_equal(chosen,sampling.representatives(x,3,406,cfg)[0])
    with pytest.warns(UserWarning):
        duplicated,info=sampling.representatives(np.ones((10,6)),4,406,cfg)
    assert len(set(duplicated))==4 and info['empty_cluster_fills']==3


def test_subsets_preserve_singletons_all_classes_and_reject_val_leakage(tmp_path):
    rows=[{'split':'train','relative_path':f'{label}/{i}.jpg','label_id':label,'sha256':f'sha-{label}-{i}'}
          for label,n in enumerate([1,4,30]) for i in range(n)]
    x=np.random.default_rng(5).normal(size=(len(rows),8)).astype('float32')
    cfg={'caps':[2,4,8],'members_per_cap':2,'sampling_seed':406,'sampling':'kmeans',
         'kmeans':{'n_init':2,'max_iter':30,'minibatch_threshold':2048,'batch_size':128}}
    result=sampling.build_subsets(tmp_path,rows,x,['a','b','c'],cfg,{'weights':'pretrained-only'})
    assert len(result['subsets'])==6
    for item in result['subsets']:
        selected=load_json(tmp_path/item['file'])
        assert selected['class_counts']==[1,min(4,item['cap']),item['cap']]
        assert len(selected['train_indices'])==len(set(selected['train_indices']))
        assert 0 in selected['train_indices']
    contaminated=[dict(row) for row in rows];contaminated[0]['split']='val'
    with pytest.raises(ValueError,match='train records only'):
        sampling.build_subsets(tmp_path/'bad',contaminated,x,['a','b','c'],cfg,{})
    first=tmp_path/result['subsets'][0]['file'];first.write_text('{}')
    with pytest.raises(ValueError,match='IDs changed'):
        sampling.build_subsets(tmp_path,rows,x,['a','b','c'],cfg,{'weights':'pretrained-only'})


def test_atomic_quota_failure_keeps_previous_checkpoint(tmp_path,monkeypatch):
    path=tmp_path/'last.pt'
    weights.atomic_checkpoint(path,{'epoch':1})
    before=file_sha256(path)
    def fail(*args):raise OSError(122,'Disk quota exceeded')
    monkeypatch.setattr(torch,'save',fail)
    with pytest.raises(OSError):weights.atomic_checkpoint(path,{'epoch':2})
    assert file_sha256(path)==before and not path.with_suffix('.pt.tmp').exists()


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=LoRALinear(nn.Linear(3,8),rank=2,alpha=4)
    def forward(self,x):return F.normalize(self.proj(x),dim=1)


def tiny_encode(images,model,*args):
    x=torch.from_numpy(np.stack([np.asarray(im,dtype=np.float32).mean((0,1))/255. for im in images]))
    return model(x)


def test_independent_member_exact_resume_with_ema_and_frozen_base(tmp_path,monkeypatch):
    from PIL import Image
    root=tmp_path/'images';root.mkdir()
    rows=[]
    for split,n in [('train',30),('val',12)]:
        for i in range(n):
            path=root/f'{split}_{i}.png'
            Image.new('RGB',(12,8),((i*31)%255,(i*47)%255,(i*59)%255)).save(path)
            rows.append({'relative_path':path.name,'split':split,'label_id':i%6,'sha256':file_sha256(path)})
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    labels=[str(i) for i in range(6)]
    support=[{'label':label,'train':'5','unique_images':'7'} for label in labels]
    cfg={'epochs':2,'effective_batch':8,'micro_batch':2,'workers':0,'lr_head':.001,'lr_lora':.001,
         'weight_decay_head':.0001,'weight_decay_lora':0.,'tau':1.,'ema_decay':.99,
         'warmup_min_steps':2,'warmup_fraction':.01,'minimum_lr_fraction':.1,'checkpoint_steps':1}
    def make():
        torch.manual_seed(6)
        return TinyEncoder(),CountryHead(8,6)
    model,head=make();base=copy.deepcopy(model.proj.base.state_dict())
    args=(406,model,head,None,root,train,val,labels,support,cfg,{'split':'fixed'})
    training.fit_member(tmp_path/'full',*args,encode_fn=tiny_encode)
    for name,value in model.proj.base.state_dict().items():torch.testing.assert_close(value,base[name],atol=0,rtol=0)
    model,head=make()
    save=training.atomic_checkpoint
    def interrupt(path,state):
        save(path,state)
        if Path(path).name=='last.pt' and state['epoch']==1 and state['offset']==8:
            raise RuntimeError('power failure')
    monkeypatch.setattr(training,'atomic_checkpoint',interrupt)
    args=(406,model,head,None,root,train,val,labels,support,cfg,{'split':'fixed'})
    with pytest.raises(RuntimeError,match='power failure'):
        training.fit_member(tmp_path/'resume',*args,encode_fn=tiny_encode)
    monkeypatch.setattr(training,'atomic_checkpoint',save)
    model,head=make()
    training.fit_member(tmp_path/'resume',406,model,head,None,root,train,val,labels,support,cfg,
                        {'split':'fixed'},encode_fn=tiny_encode)
    a=torch.load(tmp_path/'full/last.pt',weights_only=True)
    b=torch.load(tmp_path/'resume/last.pt',weights_only=True)
    assert a['steps']==b['steps']==8 and a['ema']['updates']==b['ema']['updates']
    for field in ('head','adapters'):
        for name in a[field]:torch.testing.assert_close(a[field][name],b[field][name],atol=0,rtol=0)
    for name in a['ema']['shadow']:torch.testing.assert_close(a['ema']['shadow'][name],b['ema']['shadow'][name],atol=0,rtol=0)


def test_classifier_retraining_exact_resume_uses_full_train_prior(tmp_path,monkeypatch):
    torch.manual_seed(7)
    x=F.normalize(torch.randn(25,8),dim=1);y=torch.arange(25)%6
    vx=x[:12];vy=y[:12];labels=list('abcdef')
    support=[{'label':label,'train':'4','unique_images':'10'} for label in labels]
    cfg={'epochs':3,'batch_size':8,'lr':.001,'weight_decay':.0001,'tau':1.,'ema_decay':.99}
    args=(406,(x,y),(vx,vy),labels,support,cfg,{'frozen_backbone':'fixed'})
    training.fit_classifier(tmp_path/'full',*args)
    save=training.atomic_checkpoint
    def interrupt(path,state):
        save(path,state)
        if Path(path).name=='last.pt' and state['epoch']==1:raise RuntimeError('classifier interrupted')
    monkeypatch.setattr(training,'atomic_checkpoint',interrupt)
    with pytest.raises(RuntimeError):training.fit_classifier(tmp_path/'resume',*args)
    monkeypatch.setattr(training,'atomic_checkpoint',save)
    result=training.fit_classifier(tmp_path/'resume',*args)
    assert result['spec']['class_counts']==[5,4,4,4,4,4]
    for filename in ('best.pt','last.pt'):
        a=torch.load(tmp_path/'full'/filename,weights_only=True)
        b=torch.load(tmp_path/'resume'/filename,weights_only=True)
        for key in a['head']:torch.testing.assert_close(a['head'][key],b['head'][key],atol=0,rtol=0)


def test_three_seed_pipeline_seals_all_before_test_and_preserves_sources(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from transformers import CLIPVisionConfig,CLIPVisionModelWithProjection
    from geofusion import lt_soups_suite as suite
    from geofusion.residual_cache import atomic_json
    labels=list('abcdef')
    support=[{'label':label,'train':'4','unique_images':'10' if i<3 else '30'} for i,label in enumerate(labels)]
    root=tmp_path;images=root/'data/compressed_dataset';images.mkdir(parents=True)
    rows=[]
    for split,n in [('train',24),('val',12),('test',12)]:
        for i in range(n):
            path=images/f'{split}_{i}.png'
            Image.new('RGB',(20,12),((i*31+1)%255,(i*47+2)%255,(i*59+3)%255)).save(path)
            rows.append({'relative_path':path.name,'split':split,'label_id':str(i%6),
                         'label':labels[i%6],'sha256':file_sha256(path)})
    torch.manual_seed(8)
    cfg=CLIPVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,image_size=28,patch_size=14,projection_dim=8)
    pretrained=CLIPVisionModelWithProjection(cfg).eval().requires_grad_(False)
    def encode(images,model,processor,device,size):
        arrays=np.stack([np.asarray(im.resize((28,28)),dtype=np.float32).transpose(2,0,1)/255. for im in images])
        return F.normalize(model(torch.from_numpy(arrays)).image_embeds,dim=1)
    all_images=[Image.open(images/r['relative_path']).convert('RGB') for r in rows]
    with torch.no_grad():frozen=encode(all_images,pretrained,None,torch.device('cpu'),None).numpy()
    cache=root/'frozen';cache.mkdir();np.save(cache/'features.npy',frozen)
    args=SimpleNamespace(root=root,baseline=root/'baseline',output=root/'new',frozen_cache=cache,subsets=root/'subsets')
    config=load_json(Path(__file__).resolve().parents[1]/'configs/lt_soups_geolocation.json')
    config=copy.deepcopy(config);config.update(caps=[1,2,4],members_per_cap=1)
    config['lora']={'rank':2,'alpha':4,'last_blocks':2}
    for key in ('warmup','finetune','classifier','reranker'):config[key]['epochs']=2
    config['finetune'].update(micro_batch=2,effective_batch=4,workers=0,checkpoint_steps=2)
    config['warmup']['batch_size']=8;config['classifier']['batch_size']=8;config['reranker']['batch_size']=8
    train=[r for r in rows if r['split']=='train']
    subsets=sampling.build_subsets(args.subsets,train,frozen[:24],labels,config,
        {'manifest_sha256':'fixed','frozen_features_sha256':file_sha256(cache/'features.npy')})
    monkeypatch.setattr(suite,'MANIFEST','fixed')
    suite.validate_subsets(args.subsets,rows,labels,config,file_sha256(cache/'features.npy'))
    for seed in config['seeds']:
        directory=args.baseline/f'seed_{seed}';(directory/'features').mkdir(parents=True)
        np.save(directory/'features/global.npy',frozen)
        torch.manual_seed(seed)
        head=CountryHead(8,6).eval()
        torch.save({'head':head.state_dict()},directory/'inference.pt')
        with torch.no_grad():base=head(torch.from_numpy(frozen[36:]));ids=base.topk(5,1).indices
        suite.evaluate(directory/'test',ids,base.gather(1,ids),torch.arange(12)%6,rows[36:],labels,support,'fixed',seed)
    proof={'frozen_release':'unchanged'}
    plan={'native_weights':{'revision':'fixed'},'source_sha256':{},'baseline_inputs':proof}
    before={str(p.relative_to(root)):file_sha256(p) for folder in (args.baseline,cache)
            for p in folder.rglob('*') if p.is_file()}
    monkeypatch.setattr(suite,'new_encoder',lambda *args:(copy.deepcopy(pretrained),None))
    monkeypatch.setattr(suite,'encode_train',encode)
    monkeypatch.setattr(suite,'verify_sources',lambda *args:proof)
    def build(directory,records,data_root,model,processor,device,spec):
        directory.mkdir(parents=True,exist_ok=True)
        with torch.no_grad():features=encode(all_images,model,None,device,None).numpy()
        np.save(directory/'global.npy',features)
        np.save(directory/'crops.npy',np.repeat(features[:,None,:],4,axis=1))
        atomic_json(directory/'paths.json',[r['relative_path'] for r in records])
        meta={'dimension':8,'fingerprint':'fixed','sha256':{name:file_sha256(directory/name)
              for name in ('global.npy','crops.npy','paths.json')}}
        atomic_json(directory/'complete.json',meta)
        return meta
    monkeypatch.setattr(suite,'build_cache',build)
    prepared=(labels,rows,support,{'manifest_sha256':'fixed'})
    for seed in config['seeds']:
        result=suite.train_seed(args,seed,prepared,config,None,subsets,plan,torch.device('cpu'))
        assert result['test_evaluated'] is False
        assert not (args.output/f'seed_{seed}/ltsoups_rerank/test').exists()
    split=suite.split_cache
    def guarded(*values,**kwargs):
        if values[3]=='test':
            sealed=load_json(args.output/'all_seeds_sealed_before_test.json')
            assert {s['seed'] for s in sealed['seeds']}=={406,407,408}
        return split(*values,**kwargs)
    monkeypatch.setattr(suite,'split_cache',guarded)
    completed=suite.evaluate_all(args,prepared,config,plan,torch.device('cpu'))
    assert completed['all_three_seeds_complete'] and completed['rerank_top5_preserved']
    assert len(completed['results'])==4
    assert before=={str(p.relative_to(root)):file_sha256(p) for folder in (args.baseline,cache)
                   for p in folder.rglob('*') if p.is_file()}
