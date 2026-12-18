import json

import numpy as np
import pytest

from geofusion.discriminative_local import (combine,local_feature,lme,metrics,pair_evidence,search,top5)


def sample(n=16,k=10):
    rng=np.random.default_rng(406)
    z=rng.normal(size=(n,4,k))
    return {'logits':z,'baseline':rng.normal(size=(n,k)),
        'dense':rng.normal(size=(n,k)),'old_lme':lme(z),'base_lambda':.5,'base_beta':.75,
        'candidates':np.tile(np.arange(k),(n,1)),'y':np.arange(n)%k}


def test_user_example_keeps_signed_margins_and_focuses_on_discriminative_crop():
    z=np.array([[[.92,.91],[.75,.74],[.83,.76],[.87,.15]]])
    p,detail=pair_evidence(z,.2,True)
    assert detail['weights'][0,3,0]==pytest.approx(.9122,abs=.0001)
    assert detail['margins'][0,0]==pytest.approx(.660,abs=.002)
    np.testing.assert_allclose(p[:,0],-p[:,1])
    swapped,sw=pair_evidence(z[:,:,::-1],.2,True)
    np.testing.assert_allclose(sw['weights'],detail['weights'])
    np.testing.assert_allclose(swapped,p[:,::-1])
    np.testing.assert_allclose(sw['margins'],-detail['margins'])


def test_exact_uniform_pair_identity_and_matched_mean_ranking_in_the_full_fusion():
    data=sample();mu=data['logits'].mean(1)
    p=pair_evidence(data['logits'])
    np.testing.assert_allclose(p,10/9*(mu-mu.mean(1)[:,None]),rtol=1e-12,atol=1e-12)
    for a in [0,.125,.5,1.5]:
        for b in [0,.75,1.5]:
            mean=combine(data,'E1_mean',a,b);uniform=combine(data,'E3_pair_uniform',a,b)
            np.testing.assert_allclose((mean-uniform)-(mean-uniform).mean(1)[:,None],0,atol=1e-12)
            np.testing.assert_array_equal(top5(mean,data['candidates'])[0],top5(uniform,data['candidates'])[0])
    # K=2 needs the 1/2 coefficient to reproduce the illustrative pair margin.
    p,d=pair_evidence(data['logits'][:,:,:2],.2,True)
    np.testing.assert_allclose(.5*(p[:,0]-p[:,1]),d['margins'][:,0])


def test_pair_scores_are_permutation_equivariant_and_ignore_shared_region_bias():
    data=sample();z=data['logits'];p=pair_evidence(z,.5)
    perm=np.random.default_rng(7).permutation(10)
    np.testing.assert_allclose(pair_evidence(z[:,:,perm],.5),p[:,perm],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(pair_evidence(z[:,::-1,:],.5),p,rtol=1e-12,atol=1e-12)
    shifted=z+np.random.default_rng(8).normal(size=z.shape[:2])[:,:,None]
    np.testing.assert_allclose(pair_evidence(shifted,.5),p,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(p.sum(1),0,atol=1e-12)


def test_temperature_is_numerically_stable_and_rejects_invalid_values():
    z=np.array([[[1e5,-1e5],[1.,2.],[-1.,3.],[0.,0.]]])
    p,detail=pair_evidence(z,1e-300,True)
    assert np.isfinite(p).all() and np.isfinite(detail['weights']).all()
    np.testing.assert_allclose(detail['weights'].sum(1),1)
    np.testing.assert_allclose(detail['weights'][0,:,0],[1,0,0,0])
    for t in [0,-1,np.nan,np.inf]:
        with pytest.raises(ValueError,match='Temperature'):pair_evidence(z,t)
    uniform=pair_evidence(sample()['logits'])
    high=pair_evidence(sample()['logits'],1e10)
    np.testing.assert_allclose(high,uniform,atol=1e-9)


def test_opponent_changes_can_switch_the_crop_with_the_highest_weight():
    z=np.array([[[.92,.91,.90],[.75,.74,.74],[.83,.76,.13],[.87,.15,.82]]])
    _,d=pair_evidence(z,.2,True)
    assert d['pairs'].tolist()==[[0,1],[0,2],[1,2]]
    assert d['weights'][0,:,0].argmax()==3
    assert d['weights'][0,:,1].argmax()==2


def test_zero_correction_replays_frozen_baseline_without_epoch0_or_head_selection():
    data=sample()
    np.testing.assert_array_equal(combine(data,'E0_baseline',.5,.75),data['baseline'])
    np.testing.assert_array_equal(combine(data,'E0_retuned',.5,.75),data['baseline'])
    np.testing.assert_array_equal(combine(data,'E5_pair_softmax_plus_lme',0,.75,.2),data['baseline'])
    assert np.isfinite(combine(data,'E4_pair_softmax',0,.75,.2)).all()


def test_all_variants_and_grid_selection_use_frozen_top10_only_and_no_test_targets():
    data=sample();counts=np.repeat(12,124)
    for method in ['E0_retuned','E1_mean','E2_max','E3_pair_uniform','E4_pair_softmax','E5_pair_softmax_plus_lme']:
        chosen,history=search(data,method,[0,.5,.75],[.2,1],counts)
        assert chosen['test_used_for_selection'] is False
        score=combine(data,method,chosen['local_weight'],chosen['dense_weight'],chosen['temperature'])
        ids,_=top5(score,data['candidates'])
        assert ids.shape==(16,5) and np.all(ids<10)
        value=metrics(ids,data['y'],counts)
        assert value['macro_f1_supported']==chosen['val_macro_f1']
        assert len(history)==(18 if 'softmax' in method else 9)


def test_cpu_two_phase_flow_seals_all_seeds_before_test_and_preserves_original_inputs(tmp_path,monkeypatch):
    import geofusion.discriminative_local_study as task
    data=sample(12);counts=np.repeat(12,124);labels=[str(i) for i in range(124)]
    support=[{'label':str(i),'unique_images':12,'train':1,'val':1,'test':1} for i in range(124)]
    config={'seeds':[406,407,408],'coefficient_grid':[0,.5,.75], 'temperature_grid':[.2,1.],
            'candidate_run':str(tmp_path/'candidate'),'base_run':str(tmp_path/'base'),
            'uniform_run':str(tmp_path/'uniform'),'source_snapshot_sha256':'source',
            'expected_inputs':{str(s):{'inference.pt':'base-sha'} for s in [406,407,408]},
            'expected_uniform':{str(s):{'inference.pt':{'sha256':'uniform-sha'}} for s in [406,407,408]},
            'frozen_baseline':str(tmp_path/'frozen.json')}
    (tmp_path/'frozen.json').write_text(json.dumps({'baseline_id':'frozen'}))
    out=tmp_path/'new'
    def loader(c,seed,split,*args):
        if split=='test':
            assert (out/'all_seeds_sealed_before_test.json').exists()
            sealed=json.loads((out/'selection_sealed_before_test.json').read_text())
            assert all(set(v)=={'406','407','408'} for v in sealed['per_method_seed'].values())
        return dict(data,provenance={'seed':seed,'split':split},records=[
            {'relative_path':f'{i}.png','label':str(y),'label_id':int(y)} for i,y in enumerate(data['y'])])
    monkeypatch.setattr(task,'load_split',loader)
    monkeypatch.setattr(task,'compare_baseline',lambda *a:{'ordered_top5_mismatches':0})
    selection=task.validation(config,out,labels,[],support,counts)
    original=(out/'selection_sealed_before_test.json').read_bytes()
    result=task.test(config,out,selection,labels,[],support,counts)
    assert len(result)==7 and all(r['runs']==3 for r in result)
    assert (out/'selection_sealed_before_test.json').read_bytes()==original
    for seed in [406,407,408]:
        case=json.loads((out/f'seed_{seed}/pair_evidence_cases.json').read_text())
        assert case['pairs']==[[i,j] for i in range(10) for j in range(i+1,10)]
    # Changing the validation seal must reject testing before any feature access.
    (out/'selection_sealed_before_test.json').write_text('{}')
    with pytest.raises(ValueError,match='changed before test'):
        task.test(config,out,selection,labels,[],support,counts)
