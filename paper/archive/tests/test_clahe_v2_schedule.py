import json

import pytest

import geofusion.clahe_v2_schedule as task


def pair(tmp_path):
    source=str(tmp_path/'source')
    return {'source':source,'output_root':str(tmp_path/'output'),'minimum_break_seconds':0,
            'user_waived_four_hour_break':True,'authorization':'Explicit user request: no 4h break',
            'jobs':{m:{'job_id':j,'batch':source+'/'+m+'.sbatch','comment':'v2_'+m}
                    for m,j in [('clahe','101'),('uniform_clahe','102')]}}


def description(p,mode,state='RUNNING'):
    j=p['jobs'][mode]
    return ' '.join(k+'='+v for k,v in {'JobId':j['job_id'],'Command':j['batch'],
        'WorkDir':p['source'],'Comment':j['comment'],'JobState':state,'Reason':'None'}.items())


def test_no_break_override_allows_immediate_start_without_releasing_other_jobs(tmp_path,monkeypatch):
    p=pair(tmp_path);monkeypatch.setenv('SLURM_JOB_ID','101');commands=[]
    def fake(command):
        commands.append(command)
        if command[0]=='squeue':return '101'
        return description(p,'clahe')
    monkeypatch.setattr(task,'run',fake)
    task.check_start(p,'clahe')
    assert not any(c[0] in ('sbatch','sacct') or c[:2]==['scontrol','release'] for c in commands)
    p['user_waived_four_hour_break']=False
    with pytest.raises(ValueError,match='explicit user'):task.check_start(p,'clahe')


def test_retry_pair_still_refuses_concurrent_project_allocation(tmp_path,monkeypatch):
    p=pair(tmp_path);monkeypatch.setenv('SLURM_JOB_ID','101')
    def fake(command):
        if command[0]=='squeue':return '101\n999'
        if command[-1]=='999':return 'JobId=999 WorkDir=/datastore/binhvp/DinhThienPhuc JobState=RUNNING'
        return description(p,'clahe')
    monkeypatch.setattr(task,'run',fake)
    with pytest.raises(ValueError,match='overlap'):task.check_start(p,'clahe')


def test_fusion_rejects_missing_trained_components_even_after_successful_slurm_exit(tmp_path,monkeypatch):
    p=pair(tmp_path);monkeypatch.setenv('SLURM_JOB_ID','102')
    out=tmp_path/'output/clahe';out.mkdir(parents=True)
    (out/'complete.json').write_text(json.dumps({'all_three_seeds_complete':True,'all_clahe_components_trained':False}))
    def fake(command):
        if command[0]=='squeue':return '102'
        if command[0]=='sacct':return '101|COMPLETED|'
        return description(p,'uniform_clahe')
    monkeypatch.setattr(task,'run',fake)
    with pytest.raises(ValueError,match='trained CLAHE'):task.check_start(p,'uniform_clahe')


def test_candidate_gate_updates_only_its_held_first_job_and_preserves_existing_break(tmp_path,monkeypatch):
    p=pair(tmp_path);(tmp_path/'output').mkdir()
    old=tmp_path/'candidate';old.mkdir();out=tmp_path/'candidate_output';out.mkdir()
    chain={'source':str(old),'output_root':str(out),'previous_job_id':'379557','minimum_break_seconds':14400,
        'jobs':{m:{'job_id':j,'batch':str(old/(m+'.sbatch')),'comment':'old_'+m}
                for m,j in [('adaptive','201'),('ranking','202'),('combined','203')]}}
    manifest=old/'chain_manifest.json';manifest.write_text(json.dumps(chain))
    sentinel=out/'existing_result.txt';sentinel.write_text('preserve original scientific output')
    commands=[];dependency='(null)'
    def fake(command):
        nonlocal dependency
        commands.append(command)
        if command[:2]==['scontrol','update']:
            assert command[2]=='JobId=201';dependency=command[3].split('=',1)[1];return ''
        j=command[-1];mode=next(m for m,v in chain['jobs'].items() if v['job_id']==j);v=chain['jobs'][mode]
        return ' '.join(k+'='+x for k,x in {'JobId':j,'Command':v['batch'],'WorkDir':chain['source'],
            'Comment':v['comment'],'JobState':'PENDING','Reason':'JobHeldUser',
            'Dependency':dependency if j=='201' else '(null)'}.items())
    monkeypatch.setattr(task,'run',fake)
    result=task.gate_candidates(p,manifest)
    updated=json.loads(manifest.read_text())
    assert updated['previous_job_id']=='102' and updated['minimum_break_seconds']==14400
    assert sentinel.read_text()=='preserve original scientific output'
    assert result['candidate_algorithm_unchanged'] and result['new_predecessor']=='102'
    assert not any(c[0]=='sbatch' or c[:2]==['scontrol','release'] for c in commands)
