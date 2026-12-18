from datetime import datetime,timedelta

import pytest

import geofusion.candidate_schedule as task


def test_zero_break_requires_the_explicit_new_user_override():
    ended=datetime.now().replace(microsecond=0)
    previous={'State':'COMPLETED','End':ended.isoformat()}
    with pytest.raises(ValueError,match='explicitly waives'):
        task.earliest_start(previous,0)
    assert task.earliest_start(previous,0,True)==ended
    assert task.earliest_start(previous,14400)==ended+timedelta(hours=4,minutes=5)
    with pytest.raises(ValueError,match='complete'):
        task.earliest_start(dict(previous,State='RUNNING'),0,True)


def test_startup_allows_back_to_back_but_keeps_identity_and_single_allocation_guard(tmp_path,monkeypatch):
    source=str(tmp_path/'source');job={'job_id':'201','batch':source+'/adaptive.sbatch','comment':'owned_adaptive'}
    chain={'source':source,'previous_job_id':'200','minimum_break_seconds':0,
           'user_waived_four_hour_break':True,'jobs':{'adaptive':job}}
    monkeypatch.setenv('SLURM_JOB_ID','201')
    monkeypatch.setattr(task,'run',lambda *a:' '.join(f'{k}={v}' for k,v in dict(
        JobId='201',Command=job['batch'],WorkDir=source,Comment=job['comment']).items()))
    monkeypatch.setattr(task,'active_project_jobs',lambda:['201'])
    monkeypatch.setattr(task,'accounting',lambda *a:{'State':'COMPLETED','End':datetime.now().replace(microsecond=0).isoformat()})
    task.check_start(chain,'adaptive')
    monkeypatch.setattr(task,'active_project_jobs',lambda:['201','999'])
    with pytest.raises(ValueError,match='Another project'):task.check_start(chain,'adaptive')


def test_no_break_override_does_not_bypass_failed_predecessor(tmp_path,monkeypatch):
    source=str(tmp_path/'source');job={'job_id':'201','batch':source+'/a.sbatch','comment':'owned'}
    chain={'source':source,'previous_job_id':'200','minimum_break_seconds':0,
           'user_waived_four_hour_break':True,'jobs':{'adaptive':job}}
    monkeypatch.setenv('SLURM_JOB_ID','201')
    monkeypatch.setattr(task,'run',lambda *a:f'JobId=201 Command={job["batch"]} WorkDir={source} Comment=owned')
    monkeypatch.setattr(task,'active_project_jobs',lambda:['201'])
    monkeypatch.setattr(task,'accounting',lambda *a:{'State':'FAILED','End':datetime.now().isoformat()})
    with pytest.raises(ValueError,match='did not complete'):task.check_start(chain,'adaptive')
