import json

import numpy as np
import pytest
import torch

from geofusion.learned_local_evidence import (ARMS,PairwiseCropWeighter,covered_candidate_loss,
                                             fuse_learned,selective_mask)
from geofusion.discriminative_local import pair_evidence,metrics,top5
from geofusion.learned_local_study import (assert_sealed,infer_selected,predict_evidence,
                                         tensor_data,train_and_select,test_selected as run_test_selected)


def example(n=9,k=10,dimension=8):
    torch.manual_seed(4)
    candidates=torch.arange(k).repeat(n,1)
    return dict(crops=torch.randn(n,4,dimension),global_features=torch.randn(n,dimension),
                logits=torch.randn(n,4,k),global_logits=torch.randn(n,k),candidates=candidates)


@pytest.mark.parametrize('arm',ARMS)
def test_trained_nonuniform_weights_are_swap_symmetric_and_permutation_equivariant(arm):
    x=example();model=PairwiseCropWeighter(arm,torch.randn(12,8),dimension=8,projection=4,hidden=9)
    torch.nn.init.normal_(model.weight_net[-1].weight)
    p,d=model(**x,details=True)
    assert (d['weights'].max(1).values>.251).any()
    torch.testing.assert_close(d['weights'].sum(1),torch.ones_like(d['margins']))
    torch.testing.assert_close(p.sum(1),torch.zeros(len(p)),atol=2e-6,rtol=0)
    perm=torch.tensor([5,1,7,0,4,3,9,8,2,6])
    changed=dict(x,logits=x['logits'][:,:,perm],global_logits=x['global_logits'][:,perm],
                 candidates=x['candidates'][:,perm])
    pp,dd=model(**changed,details=True)
    torch.testing.assert_close(pp,p[:,perm],atol=2e-6,rtol=2e-6)
    # Directly reverse the only pair, with all conditional features nonuniform.
    xx={key:(value[:,:,:2] if key=='logits' else value[:,:2] if key in ('global_logits','candidates') else value)
        for key,value in x.items()}
    _,before=model(**xx,details=True)
    yy=dict(xx,logits=xx['logits'].flip(2),global_logits=xx['global_logits'].flip(1),candidates=xx['candidates'].flip(1))
    _,after=model(**yy,details=True)
    torch.testing.assert_close(before['weights'],after['weights'])
    torch.testing.assert_close(before['margins'],-after['margins'])
    # Region order must not change the aggregate.
    torch.testing.assert_close(model(**dict(x,crops=x['crops'].flip(1),logits=x['logits'].flip(1))),p)


def test_uniform_override_matches_closed_form_even_after_training():
    x=example();model=PairwiseCropWeighter('E9_full',torch.randn(12,8),dimension=8,projection=4,hidden=9)
    torch.nn.init.normal_(model.weight_net[-1].weight)
    actual=model(**x,uniform=True).detach().numpy()
    np.testing.assert_allclose(actual,pair_evidence(x['logits'].numpy()),rtol=2e-6,atol=2e-6)


def test_loss_ignores_uncovered_targets_without_inserting_ground_truth():
    scores=torch.randn(3,3,requires_grad=True);candidates=torch.tensor([[0,1,2],[2,3,4],[0,2,3]])
    before=candidates.clone();y=torch.tensor([1,1,0]);counts=torch.arange(1,8)
    loss,n=covered_candidate_loss(scores,candidates,y,counts)
    assert n==2;loss.backward()
    torch.testing.assert_close(scores.grad[1],torch.zeros(3))
    assert scores.grad[0].abs().sum()>0
    torch.testing.assert_close(candidates,before)
    other=torch.randn(2,3,requires_grad=True)
    zero,n=covered_candidate_loss(other,candidates[:2],torch.tensor([6,6]),counts)
    zero.backward();assert n==0 and zero.item()==0 and not other.grad.any()


def test_feature_table_uses_only_global_candidates_and_preserves_crop_logits():
    from geofusion.foundation_train import CountryHead
    from geofusion.local_evidence_data import feature_table
    torch.manual_seed(8)
    gx=torch.randn(7,8);crops=torch.randn(7,4,8)
    head,local=CountryHead(8,14),CountryHead(8,14)
    records=[{'relative_path':f'{i}.jpg','label_id':13} for i in range(7)]
    data=feature_table(gx.numpy(),crops.numpy(),records,head,local,.5)
    expected=torch.argsort(head(gx),dim=1,descending=True,stable=True)[:,:10].detach().numpy()
    np.testing.assert_array_equal(data['candidates'],expected)
    raw=local(crops.reshape(-1,8)).reshape(7,4,14).detach().numpy()
    np.testing.assert_allclose(data['logits'],np.take_along_axis(raw,expected[:,None,:],2))
    changed=feature_table(gx.numpy(),crops.numpy(),[dict(r,label_id=0) for r in records],head,local,.5)
    np.testing.assert_array_equal(changed['candidates'],data['candidates'])
    np.testing.assert_array_equal(changed['baseline'],data['baseline'])


def test_small_network_actually_learns_region_reliability():
    torch.set_num_threads(1);torch.manual_seed(5)
    n=64;y=torch.arange(n)%2;sign=(1-2*y).float()
    x=dict(crops=torch.eye(4).repeat(n,1,1),global_features=torch.zeros(n,4),
           candidates=torch.tensor([0,1]).repeat(n,1),global_logits=torch.zeros(n,2))
    delta=torch.stack((3*sign,-4*sign,torch.zeros(n),torch.zeros(n)),1)
    x['logits']=torch.stack((delta/2,-delta/2),2)
    model=PairwiseCropWeighter('E6_pair_crop',torch.randn(2,4),dimension=4,projection=4,hidden=12)
    optimizer=torch.optim.Adam(model.parameters(),lr=.025)
    initial=covered_candidate_loss(model(**x),x['candidates'],y,[32,32])[0].item()
    for _ in range(60):
        loss,_=covered_candidate_loss(model(**x),x['candidates'],y,[32,32])
        optimizer.zero_grad();loss.backward();optimizer.step()
    p,d=model(**x,details=True)
    final=covered_candidate_loss(p,x['candidates'],y,[32,32])[0].item()
    assert final<initial*.2 and (p.argmax(1)==y).all()
    assert d['weights'][:,0,0].mean()>.85


def synthetic(n=16):
    x=example(n)
    data={k:v.numpy() for k,v in x.items() if k not in ('global_logits',)}
    data['global']=x['global_logits'].numpy()
    data.update(baseline=x['global_logits'].numpy().copy(),dense=np.zeros((n,10)),
                old_lme=np.zeros((n,10)),base_lambda=0.,base_beta=0.,
                y=np.arange(n)%10,provenance={'frozen':'yes'},
                records=[{'relative_path':f'{i}.jpg','label':str(i%10),'label_id':i%10} for i in range(n)])
    return data


def test_selective_execution_matches_full_scores_and_skips_confident_images():
    data=synthetic();tensors=tensor_data(data,'cpu')
    model=PairwiseCropWeighter('E9_full',torch.randn(10,8),dimension=8,projection=4,hidden=9)
    torch.nn.init.normal_(model.weight_net[-1].weight)
    choice={'gamma':.5,'beta':0.,'retain_lme':False}
    full=fuse_learned(data,predict_evidence(model,tensors),.5,0.,False)
    gap=np.diff(np.sort(data['baseline'],1)[:,-2:],axis=1).ravel()
    rule={'policy':'gap','threshold':float(np.median(gap))}
    actual,count=infer_selected(model,tensors,data,choice,selective=rule)
    mask=selective_mask(data,**rule)
    assert 0<count<len(mask)
    np.testing.assert_allclose(actual,np.where(mask[:,None],full,data['baseline']),rtol=2e-6,atol=2e-6)
    never,count=infer_selected(model,tensors,data,choice,selective={'policy':'never'})
    np.testing.assert_array_equal(never,data['baseline']);assert count==0
    zero,count=infer_selected(model,tensors,data,dict(choice,gamma=0.,retain_lme=True))
    np.testing.assert_array_equal(zero,data['baseline']);assert count==0


def test_all_arms_train_three_seeds_and_seal_before_any_test_access(tmp_path):
    torch.set_num_threads(1)
    out=tmp_path/'study';out.mkdir()
    class TinyProvider:
        labels=[str(i) for i in range(10)]
        counts=np.full(10,30);cohorts=np.full(10,30);manifest='tiny'
        support=[{'label':str(i),'train':30,'unique_images':30,'val':1,'test':1} for i in range(10)]
        protocol={'tiny':True}
        def heads(self,seed):
            from geofusion.foundation_train import CountryHead
            return None,CountryHead(8,10)
        def load(self,seed,split):
            if split=='test':
                assert (out/'all_seeds_sealed_before_test.json').exists()
                assert_sealed(out)
            return synthetic(12)
        def unchanged(self):return True
    config={'dataset':'tiny','learning_rate':.003,'epochs':2,'patience':2,'batch_size':6,
            'eval_batch_size':8,'train_gamma':1.,'tau':.5,'coefficient_grid':[0.,.5],
            'selective_thresholds':[0.,1.],'source_snapshot_sha256':'test-source'}
    provider=TinyProvider()
    selected=train_and_select(config,out,provider,torch.device('cpu'))
    for arm in ARMS:
        for seed in (406,407,408):
            choice=selected['per_arm_seed'][arm][str(seed)]
            assert choice['epoch']>=1 and choice['trained_epochs']==2
    result=run_test_selected(config,out,provider,torch.device('cpu'))
    assert result['all_three_seeds_complete'] and len(result['results'])==7
    (out/'selection_sealed_before_test.json').write_text('{}')
    with pytest.raises(ValueError,match='changed before test'):assert_sealed(out)
