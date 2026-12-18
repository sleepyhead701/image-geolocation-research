from datetime import datetime, timedelta
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from geofusion.candidate_methods import (adaptive_sizes,global_order,policy_sizes,
    rank_candidates,ranking_loss,select_policies,coverage_metrics)
from geofusion.candidate_study import load_table,save_table,table_spec

torch.set_num_threads(1)


def test_ranking_loss_uses_only_existing_eligible_candidates_and_has_correct_gradients():
    scores=torch.tensor([[3.,2.,1.,0.,-1.,-2.],[3.,2.,1.,0.,-1.,-2.]],requires_grad=True)
    targets=torch.tensor([1,5]); candidates=torch.tensor([[0,1,2,3,4],[0,1,2,3,4]])
    for kind in ['listwise','pairwise']:
        scores.grad=None
        loss,ok=ranking_loss(scores,targets,candidates,kind)
        assert ok.tolist()==[True,False] and torch.isfinite(loss)
        loss.backward()
        assert scores.grad[0,1]<0 and scores.grad[0,0]>0
        assert torch.count_nonzero(scores.grad[1])==0 and scores.grad[0,5]==0
    loss,ok=ranking_loss(scores,torch.tensor([5,5]),candidates,'listwise')
    scores.grad=None; loss.backward()
    assert not ok.any() and loss==0 and torch.count_nonzero(scores.grad)==0


def test_listwise_matches_conditional_cross_entropy_and_pairwise_uses_hard_negatives():
    scores=torch.tensor([[2.,1.,4.,3.,-8.,10.]])
    ids=torch.tensor([[0,1,2,3,4]]); y=torch.tensor([0])
    a,_=ranking_loss(scores,y,ids,'listwise')
    torch.testing.assert_close(a,torch.nn.functional.cross_entropy(scores[:,:5],y))
    b,_=ranking_loss(scores,y,ids,'pairwise',margin=1,hard_negatives=2)
    assert b==torch.tensor(2.5) # mean(1+4-2, 1+3-2); class 5 never enters.


def test_nested_candidate_pools_keep_exact_original_top5_and_allow_rank6_rescue():
    g=torch.arange(124,dtype=torch.float32).flip(0)[None]
    order=global_order(g); torch.testing.assert_close(order[:,:5],g.topk(5,1).indices)
    s=g.clone(); s[0,5]=1000
    five,_=rank_candidates(s,order,torch.tensor([5]))
    ten,_=rank_candidates(s,order,torch.tensor([10]))
    assert five[0,0]==0 and ten[0,0]==5 and five.shape==ten.shape==(1,5)
    for k in [5,10,20,124]:
        ids,_=rank_candidates(s,order,torch.tensor([k])); assert (ids<k).all()
    # Deliberate global ties must still preserve the exact old Top-5 pool.
    tied=torch.zeros(4,124); ranked=global_order(tied)
    assert torch.equal(ranked[:,:5],tied.topk(5,1).indices)
    assert torch.equal(ranked.sort(1).values,torch.arange(124).expand(4,-1))


def test_adaptive_k_uses_only_gap_and_branch_disagreement():
    gap=torch.tensor([5.,.1,5.,.1,5.,.1]); disagree=torch.tensor([0,0,1,1,2,2])
    assert adaptive_sizes(gap,disagree,.5).tolist()==[5,10,10,20,20,124]


def fixture_table(n=6):
    torch.manual_seed(406)
    g=torch.randn(n,124)
    return {'scores':g,'order':global_order(g),'gap':g.topk(2,1).values.diff(1).abs().squeeze(1),
            'branches':torch.stack([g.argmax(1),g.argmax(1)],1)}


def test_validation_selection_requires_three_seeds_and_prefers_small_pools_on_ties():
    table=fixture_table(); labels=[str(i) for i in range(124)]
    support=[{'label':str(i),'train':10,'unique_images':20} for i in range(124)]
    y=table['scores'].argmax(1)
    selected=select_policies({s:table for s in [406,407,408]},{s:y for s in [406,407,408]},labels,support)
    assert selected['chosen_policy']=='B0_top5' and selected['test_used_for_selection'] is False
    assert selected['conformal_coverage_guarantee'] is False
    with pytest.raises(ValueError,match='three'):
        select_policies({406:table},{406:y},labels,support)


def test_candidate_coverage_is_distinct_from_final_top5_and_tracks_rare_rescues():
    table=fixture_table(2); table['order']=torch.arange(124).expand(2,-1)
    table['scores']=torch.zeros(2,124); table['scores'][0,6]=10; table['scores'][1,10]=10
    y=torch.tensor([6,20]); sizes=torch.tensor([10,10])
    ids,_=rank_candidates(table['scores'],table['order'],sizes)
    support=[{'unique_images':10} for _ in range(124)]
    metrics=coverage_metrics(table,ids,y,sizes,support)
    assert metrics['pool_misses']==1 and metrics['cohorts']['1-19']['candidate_coverage']==.5
    assert metrics['cohorts']['all']['correct_top1_outside_global_top5']==1


def test_lossless_score_handoff_rejects_wrong_split_model_order_and_corruption(tmp_path):
    table=fixture_table(); records=[{'relative_path':str(i)} for i in range(6)]
    config={'expected_inputs':{'406':{'inference.pt':'base'}},'expected_uniform':{'406':{'inference.pt':{'sha256':'uniform'}}}}
    spec=table_spec(config,406,'val',records,'frozen_uniform')
    save_table(tmp_path,table,spec)
    result=load_table(tmp_path,spec,'cpu')
    for k in table: torch.testing.assert_close(result[k],table[k],rtol=0,atol=0)
    for wrong in [dict(spec,split='test'),dict(spec,base_sha256='other'),dict(spec,paths_sha256='changed')]:
        with pytest.raises(ValueError,match='changed'): load_table(tmp_path,wrong,'cpu')
    with (tmp_path/'scores.npz').open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='changed'): load_table(tmp_path,spec,'cpu')


def test_schedule_cooldown_is_from_actual_end_and_never_relies_on_job_start():
    from geofusion.candidate_schedule import earliest_start
    end=datetime(2026,12,12,20,1,4)
    assert earliest_start({'State':'COMPLETED','End':end.isoformat()},14400)==end+timedelta(hours=4,minutes=5)
    with pytest.raises(ValueError,match='complete'):
        earliest_start({'State':'RUNNING','End':end.isoformat()},14400)


def test_scheduler_preserves_unrelated_cron_entries_and_only_adds_its_exact_tag(monkeypatch):
    import geofusion.candidate_schedule as task
    original='MAILTO=""\n15 3 * * * /some/unrelated/task\n'
    content=original
    def fake(command,**kw):
        nonlocal content
        if command==['crontab','-l']:return SimpleNamespace(returncode=0,stdout=content,stderr='')
        assert command==['crontab','-'];content=kw['input'];return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(task.subprocess,'run',fake)
    chain={'source':'/owned/source','cron_tag':'owned_candidate_123'}
    result=task.edit_cron(chain,True)
    assert content.startswith(original) and result['unrelated_entries_unchanged']
    task.edit_cron(chain,True)
    assert content.count('owned_candidate_123')==1
    task.edit_cron(chain,False); assert content==original


def test_waiting_predecessor_never_releases_or_submits_jobs(tmp_path,monkeypatch):
    import geofusion.candidate_schedule as task
    chain={'output_root':str(tmp_path),'minimum_break_seconds':14400,'previous_job_id':'100',
           'expires_at_server_local':(datetime.now()+timedelta(days=1)).isoformat(),
           'jobs':{'adaptive':{'job_id':'101'}}}
    monkeypatch.setattr(task,'accounting',lambda job:{'State':'PENDING','End':'Unknown'})
    monkeypatch.setattr(task,'run',lambda *a:pytest.fail('Must not change any Slurm job'))
    result=task.release_ready(chain)
    assert result['status']=='waiting for predecessor' and result['new_slurm_jobs_submitted']==0


def test_three_stages_train_real_heads_seal_before_test_and_reuse_lossless_scores(tmp_path,monkeypatch):
    import geofusion.candidate_study as task
    from geobaseline.io import file_sha256
    from geofusion.foundation_train import CountryHead
    from geofusion.streetclip_rerank import evaluate,local_scores
    from geofusion.streetclip_xai_rerank import lock_candidates
    torch.manual_seed(406)
    labels=[str(i) for i in range(124)]
    support=[{'label':str(i),'train':1,'val':1,'test':1,'unique_images':[12,50,250,600][i%4]} for i in range(124)]
    rows=[{'relative_path':f'{split}/{i}.png','split':split,'label':str(i),'label_id':i}
          for split in ['train','val','test'] for i in range(4)]
    local=CountryHead(768,124).eval().requires_grad_(False)
    dense=CountryHead(768,124).eval().requires_grad_(False)
    features={s:torch.nn.functional.normalize(torch.randn(4,4,768),dim=-1) for s in ['train','val','test']}
    dx={s:torch.nn.functional.normalize(torch.randn(4,1,768),dim=-1) for s in ['train','val','test']}
    g=torch.randn(4,124);g[range(4),range(4)]+=10
    out=tmp_path/'output'; uniform=tmp_path/'uniform'
    config={'output_root':str(out),'uniform_run':str(uniform),'epochs':2,'ranking_alpha':.5,'margin':1.,'hard_negatives':2,
            'expected_inputs':{str(s):{'inference.pt':'base'} for s in task.SEEDS},
            'expected_uniform':{str(s):{'inference.pt':{'sha256':'uniform'}} for s in task.SEEDS}}
    def data(split):
        with torch.no_grad():
            l=local_scores(local,features[split],'classwise');d=local_scores(dense,dx[split],'classwise')
        return {'global':g,'crops':features[split],'dense':dx[split],'y':torch.arange(4),
            'records':[r for r in rows if r['split']==split], 'local':local,'uniform':dense,'lambda':.5,'beta':.75,
            'table':{'scores':g+.5*l+.75*d,'order':global_order(g),
                     'gap':g.topk(2,1).values.diff(1).abs().squeeze(1),'branches':torch.stack((l.argmax(1),d.argmax(1)),1)}}
    original=data('test')
    for seed in task.SEEDS:
        locked=lock_candidates(original['table']['scores'],g);scores,ids=locked.topk(5,1)
        evaluate(uniform/f'seed_{seed}/uniform_dense/test',ids,scores,original['y'],original['records'],labels,support,task.MANIFEST,seed)
    before={str(p):file_sha256(p) for p in uniform.rglob('*') if p.is_file()}
    original_weights={k:v.clone() for k,v in local.state_dict().items()}
    def fake_split(config,stage,scratch,seed,split,*args):
        if split=='test': assert (stage/'all_seeds_sealed_before_test.json').is_file()
        return data(split)
    monkeypatch.setattr(task,'split_data',fake_split)
    args=(tmp_path/'scratch',labels,rows,support,{},torch.device('cpu'),None)
    adaptive=task.adaptive_run(config,out/'adaptive',*args)
    assert len(adaptive['results'])==5
    ranking=task.ranking_run(config,out/'ranking',*args)
    assert {r['variant'] for r in ranking['results']}==set(task.ARMS)
    assert ranking['selection']['chosen_ranking_arm'] in ('listwise','pairwise')
    monkeypatch.setattr(task,'split_data',lambda *a:pytest.fail('Combined job must not run an encoder'))
    monkeypatch.setattr(task,'fit_heads',lambda *a:pytest.fail('Combined job must not train'))
    combined=task.combined_run(config,out/'combined',rows,labels,support,torch.device('cpu'))
    assert len(combined['results'])==5
    assert before=={str(p):file_sha256(p) for p in uniform.rglob('*') if p.is_file()}
    for k,v in local.state_dict().items():torch.testing.assert_close(v,original_weights[k],rtol=0,atol=0)
    for stage in ['adaptive','ranking','combined']:
        assert (out/stage/'all_seeds_sealed_before_test.json').is_file()
        for seed in task.SEEDS:
            assert (out/stage/f'seed_{seed}/validation_selected/test/predictions.csv').is_file()


def scheduler_chain(tmp_path):
    source=str(tmp_path/'source')
    return {'source':source,'output_root':str(tmp_path),'minimum_break_seconds':14400,
            'expires_at_server_local':(datetime.now()+timedelta(days=1)).isoformat(),'previous_job_id':'100',
            'jobs':{'adaptive':{'job_id':'101','batch':source+'/adaptive.sbatch','comment':'owned_adaptive'}}}


def test_scheduler_leaves_all_jobs_held_during_cooldown(tmp_path,monkeypatch):
    import geofusion.candidate_schedule as task
    chain=scheduler_chain(tmp_path)
    def acc(job):
        return {'State':'PENDING','End':'Unknown'} if job=='101' else {'State':'COMPLETED','End':(datetime.now()-timedelta(minutes=20)).isoformat()}
    monkeypatch.setattr(task,'accounting',acc)
    monkeypatch.setattr(task,'run',lambda *a:pytest.fail('Cooldown must not allocate or release anything'))
    result=task.release_ready(chain)
    assert result['status']=='GPU-free cooldown'


def test_scheduler_only_releases_exact_owned_job_after_actual_end_plus_break(tmp_path,monkeypatch):
    import geofusion.candidate_schedule as task
    chain=scheduler_chain(tmp_path);commands=[];released=False
    def acc(job):
        return {'State':'PENDING','End':'Unknown'} if job=='101' else {'State':'COMPLETED','End':(datetime.now()-timedelta(hours=5)).isoformat()}
    monkeypatch.setattr(task,'accounting',acc);monkeypatch.setattr(task,'active_project_jobs',lambda:[])
    def fake(command):
        nonlocal released
        commands.append(command)
        if command[:2]==['scontrol','update']:return ''
        if command[:2]==['scontrol','release']:released=True;return ''
        j=chain['jobs']['adaptive']
        return ' '.join(f'{k}={v}' for k,v in dict(JobId='101',Command=j['batch'],WorkDir=chain['source'],
            Comment=j['comment'],JobState='PENDING',Reason='Priority' if released else 'JobHeldUser',Dependency='(null)').items())
    monkeypatch.setattr(task,'run',fake)
    result=task.release_ready(chain)
    assert released and result['status']=='released existing job'
    assert all('101' in ' '.join(c) for c in commands) and not any(c[0]=='sbatch' for c in commands)
    # Further cron ticks must leave a released but queued job alone.
    commands.clear();result=task.release_ready(chain)
    assert result['status']=='existing released job is queued'
    assert not any(c[:2] in (['scontrol','update'],['scontrol','release']) for c in commands)


def test_scheduler_stops_its_own_entry_after_predecessor_failure(tmp_path,monkeypatch):
    import geofusion.candidate_schedule as task
    chain=scheduler_chain(tmp_path);removed=[]
    monkeypatch.setattr(task,'accounting',lambda job:{'State':'PENDING' if job=='101' else 'FAILED','End':'Unknown'})
    monkeypatch.setattr(task,'edit_cron',lambda c,install:removed.append(install))
    monkeypatch.setattr(task,'run',lambda *a:pytest.fail('Failed predecessor must never release a job'))
    result=task.release_ready(chain)
    assert result['status']=='stopped after predecessor failure' and removed==[False]
