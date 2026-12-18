import json

import pytest
import torch

from geobaseline.io import file_sha256
from geofusion.streetclip_lora_rerank import CONFIG
from geofusion.trained_clahe_head import fit_reranker,load_trained_head,verify_trained_checkpoint

torch.set_num_threads(1)


@pytest.fixture
def trained_but_baseline_wins(tmp_path):
    torch.manual_seed(406)
    labels=[str(i) for i in range(6)]
    support=[{'label':str(i),'train':4,'val':1,'test':1,'unique_images':12} for i in range(6)]
    y=torch.arange(6).repeat(4);vy=torch.arange(6)
    x=torch.nn.functional.normalize(torch.randn(24,2,8),dim=-1)
    vx=torch.nn.functional.normalize(torch.randn(6,2,8),dim=-1)
    base=torch.zeros(24,6);base[torch.arange(24),y]=8
    val=torch.eye(6)*8
    chosen=fit_reranker(tmp_path,406,(x,y,base),(vx,vy,val),labels,support,torch.device('cpu'),
                       {'test':'baseline perfect; lambda0 must stay allowed'},config=dict(CONFIG,epochs=3,batch_size=8))
    return tmp_path,chosen


def test_zero_weight_fallback_keeps_a_real_trained_component_for_later_fusion(trained_but_baseline_wins):
    directory,chosen=trained_but_baseline_wins
    assert chosen['weight']==0 and chosen['baseline_fallback']
    assert chosen['epoch']>=1 and chosen['head_training_steps']>=1 and chosen['best_positive_weight']>0
    assert chosen['component_is_trained'] and chosen['baseline_fallback_replaces_component'] is False
    info=verify_trained_checkpoint(directory)
    assert info['head_epoch']==chosen['epoch']
    state=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    assert state['initial_model_sha256']!=state['trained_model_sha256']
    head=load_trained_head(directory,'cpu')
    for name,value in head.state_dict().items():torch.testing.assert_close(value,state['model'][name],rtol=0,atol=0)
    assert not any(p.requires_grad for p in head.parameters())


@pytest.mark.parametrize('change',['epoch0','untrained','bytes'])
def test_component_verification_rejects_the_original_bug_and_changed_inputs(trained_but_baseline_wins,change):
    directory,_=trained_but_baseline_wins
    if change=='bytes':
        with (directory/'best.pt').open('ab') as f:f.write(b'corruption')
        with pytest.raises(ValueError,match='bytes changed'):verify_trained_checkpoint(directory)
        return
    state=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    meta=json.loads((directory/'training_complete.json').read_text())
    if change=='epoch0':state['epoch']=meta['epoch']=0
    else:state['initial_model_sha256']=state['trained_model_sha256']
    torch.save(state,directory/'best.pt');meta['checkpoint_sha256']=file_sha256(directory/'best.pt')
    (directory/'training_complete.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='epoch zero|initialization'):
        verify_trained_checkpoint(directory)
