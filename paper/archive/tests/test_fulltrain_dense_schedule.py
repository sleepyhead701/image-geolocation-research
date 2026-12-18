from datetime import datetime,timedelta
import json
import pytest

import geofusion.fulltrain_dense_schedule as task


def pair(tmp_path):
    source=str(tmp_path/'source')
    return {'source':source,'output_root':str(tmp_path/'output'),'minimum_break_seconds':14400,
            'jobs':{m:{'job_id':j,'batch':source+'/'+m+'.sbatch','comment':'pair_'+m}
                    for m,j in [('uniform_dense','101'),('xai_dense','102')]}}


def description(p,mode,**extra):
    j=p['jobs'][mode]
    f=dict(JobId=j['job_id'],Command=j['batch'],WorkDir=p['source'],Comment=j['comment'],
           JobState='PENDING',Reason='JobHeldUser',Dependency='afterok:101(unfulfilled)')
    f.update(extra)
    return ' '.join(k+'='+v for k,v in f.items())


def test_four_hour_break_includes_guard_without_gpu_sleep():
    now=datetime(2026,12,11,20,0,0)
    assert task.second_begin(now,14400)==now+timedelta(hours=4,minutes=5)
    with pytest.raises(ValueError,match='four hours'):task.second_begin(now,0)


def test_rejects_other_job_or_changed_source(tmp_path):
    p=pair(tmp_path)
    task.validate_job(p,'xai_dense',description(p,'xai_dense'))
    with pytest.raises(ValueError,match='outside this exact'):
        task.validate_job(p,'xai_dense',description(p,'xai_dense',Command='/other/person/job.sbatch'))


def test_second_is_delayed_before_release_and_no_new_job_is_submitted(tmp_path,monkeypatch):
    p=pair(tmp_path);out=tmp_path/'output/uniform_dense';out.mkdir(parents=True)
    (out/'complete.json').write_text(json.dumps({'mode':'uniform_dense','all_three_seeds_complete':True,'old_inputs_unchanged':True}))
    monkeypatch.setattr(task,'check_current',lambda *a:None)
    commands=[];start=None;released=False
    def fake(command):
        nonlocal start,released
        commands.append(command)
        if command[:2]==['scontrol','update']:
            start=command[-1].split('=',1)[1];return ''
        if command[:2]==['scontrol','release']:
            assert start is not None;released=True;return ''
        return description(p,'xai_dense',EligibleTime=start or 'Unknown',Reason='Dependency' if released else 'JobHeldUser')
    monkeypatch.setattr(task,'run',fake)
    task.release_second(p)
    assert released and not any(c[0]=='sbatch' for c in commands)
    assert all('102' in ' '.join(c) for c in commands)
    assert json.loads((tmp_path/'output/second_job_release.json').read_text())['minimum_break_seconds']==14400


def test_failed_uniform_never_releases_second(tmp_path,monkeypatch):
    p=pair(tmp_path);out=tmp_path/'output/uniform_dense';out.mkdir(parents=True)
    (out/'complete.json').write_text(json.dumps({'mode':'uniform_dense','all_three_seeds_complete':False}))
    monkeypatch.setattr(task,'check_current',lambda *a:None)
    monkeypatch.setattr(task,'run',lambda *a:pytest.fail('Must not touch Slurm after scientific failure'))
    with pytest.raises(ValueError,match='did not complete'):task.release_second(p)
