import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from geobaseline.io import file_sha256, load_json
from geofusion import lt_soups_reranker_retrain as suite
from geofusion.foundation_train import CountryHead
from geofusion.residual_cache import atomic_json


def test_original_config_and_tau05_classifier_are_required():
    root=Path(__file__).resolve().parents[1]
    config=load_json(root/'configs/lt_soups_classifier_tau05.json')
    plan={'config':copy.deepcopy(config)}
    suite.validate_config(config,plan)
    for stage,key in [('classifier','tau'),('reranker','epochs'),('reranker','lr')]:
        bad=copy.deepcopy(config);bad[stage][key]+=1
        with pytest.raises(ValueError):suite.validate_config(bad,plan)
    bad=copy.deepcopy(config);bad['classifier']['tau']=1.
    with pytest.raises(ValueError):suite.validate_config(bad,{'config':bad})


def test_three_seed_local_only_training_selection_sealing_replay_and_preservation(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    labels=list('abcdef')
    support=[{'label':label,'train':'4','unique_images':'10' if i<3 else '30'} for i,label in enumerate(labels)]
    rows=[{'relative_path':f'{split}_{i}.jpg','split':split,'label_id':str(i%6),'label':labels[i%6]}
          for split,n in [('train',24),('val',12),('test',12)] for i in range(n)]
    x=np.random.default_rng(45).normal(size=(48,8)).astype('float32')
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    args=SimpleNamespace(source_run=tmp_path/'old_lt',classifier_run=tmp_path/'old_control',
                         baseline=tmp_path/'baseline',output=tmp_path/'new_reranker')
    config={'reranker':dict(suite.CONFIG,epochs=2,batch_size=8)}
    plan={'config':config,'inputs':{},'baseline_inputs':{'proof':'frozen'}}
    for seed in suite.SEEDS:
        cache=args.source_run/f'seed_{seed}/features';cache.mkdir(parents=True)
        np.save(cache/'global.npy',x);np.save(cache/'crops.npy',np.repeat(x[:,None,:],4,axis=1))
        d=args.classifier_run/f'seed_{seed}';d.mkdir(parents=True)
        torch.manual_seed(seed)
        head=CountryHead(8,6)
        bundle={'seed':seed,'head':head.state_dict(),'local_head':CountryHead(8,6).state_dict(),
                'lambda':.75,'deltas':{'fixed':torch.ones(2,2)},'scale':25.}
        torch.save(bundle,d/'inference.pt')
        plan['inputs'][str(seed)]={'classifier_bundle_sha256':file_sha256(d/'inference.pt')}
        tx=torch.from_numpy(x[36:]);y=torch.arange(12)%6
        with torch.no_grad():base=head(tx);ids=base.topk(5,dim=1).indices
        paths=(d/'classifier_tau05_global/test',d/'classifier_tau05_fixed_rerank/test',
               args.source_run/f'seed_{seed}/ltsoups_rerank/test',args.baseline/f'seed_{seed}/test')
        for path in paths:suite.evaluate(path,ids,base.gather(1,ids),y,rows[36:],labels,support,'toy',seed)
    args.output.mkdir()
    protected={name:suite.inventory(getattr(args,name)) for name in ('source_run','classifier_run')}
    baseline_before=suite.inventory(args.baseline)
    atomic_json(args.output/'protected_input_inventory.json',protected)
    actual_fit=suite.fit_reranker;calls=[]
    def checked_fit(directory,seed,train,validation,labels,support,device,provenance,config):
        assert len(train[1])==24 and len(validation[1])==12
        assert not train[2].requires_grad and not validation[2].requires_grad
        assert config['tau']==.5 and config['method']=='classwise'
        calls.append(seed)
        return actual_fit(directory,seed,train,validation,labels,support,device,provenance,config=config)
    monkeypatch.setattr(suite,'fit_reranker',checked_fit)
    monkeypatch.setattr(suite,'MANIFEST','toy')
    monkeypatch.setattr(suite,'COUNTS',{'train':24,'val':12,'test':12})
    monkeypatch.setattr(suite,'verify_sources',lambda *args:plan['baseline_inputs'])
    prepared=labels,rows,support,{}
    for seed in suite.SEEDS:
        done=suite.train_seed(args,seed,prepared,config,plan,torch.device('cpu'))
        assert done['selection']['local']['weight'] in suite.WEIGHTS
        original=suite.load_weights(args.classifier_run/f'seed_{seed}/inference.pt')
        new=suite.load_weights(args.output/f'seed_{seed}/inference.pt')
        assert suite.tensors_equal(original['head'],new['head'])
        assert suite.tensors_equal(original['deltas'],new['deltas'])
        assert not (args.output/f'seed_{seed}/classifier_tau05_retrained_rerank/test').exists()
    split=suite.global_split
    def guarded(cache,rows,partition,device):
        if partition=='test':
            seal=load_json(args.output/'all_seeds_sealed_before_test.json')
            assert {s['seed'] for s in seal['seeds']}==set(suite.SEEDS)
        return split(cache,rows,partition,device)
    monkeypatch.setattr(suite,'global_split',guarded)
    result=suite.evaluate_all(args,prepared,config,plan,torch.device('cpu'))
    assert calls==[406,407,408]
    assert result['reranker_retrained'] and not result['classifier_retrained'] and not result['encoder_retrained']
    assert result['global_replay_passed'] and result['rerank_top5_preserved']
    assert len(result['results'])==5 and result['training_runs']==3
    for name in protected:assert suite.inventory(getattr(args,name))==protected[name]
    assert suite.inventory(args.baseline)==baseline_before
