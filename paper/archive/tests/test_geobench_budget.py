import json
import pytest
from geofusion.geobench_budget import ensure_plan,requeue_if_due


def test_source_only_compatibility_keeps_the_committed_journal_fingerprint(tmp_path):
    prior={'model':'same','manifest':'same','source_sha256':'old'}
    (tmp_path/'plan.json').write_text(json.dumps(prior))
    compatible=tmp_path/'compatible.json';compatible.write_text(json.dumps([{'old':'old','new':'new'}]))
    proposed=dict(prior,source_sha256='new')
    assert ensure_plan(tmp_path,proposed,compatible)==prior
    assert (tmp_path/'compatible_resume_implementation.json').exists()


def test_compatibility_never_authorizes_model_or_dataset_changes(tmp_path):
    prior={'model':'a','manifest':'test1','source_sha256':'old'}
    (tmp_path/'plan.json').write_text(json.dumps(prior))
    compatible=tmp_path/'compatible.json';compatible.write_text(json.dumps([{'old':'old','new':'new'}]))
    for proposed in (dict(prior,model='b',source_sha256='new'),dict(prior,manifest='test2',source_sha256='new')):
        with pytest.raises(ValueError):ensure_plan(tmp_path,proposed,compatible)


def test_budget_outside_a_matching_slurm_job_never_touches_another_job(tmp_path,monkeypatch):
    monkeypatch.setenv('GEO_VLM_BUDGET_SECONDS','300')
    monkeypatch.setenv('SLURM_JOB_ID','123')
    monkeypatch.setenv('SLURM_JOB_NAME','someone_else')
    with pytest.raises(RuntimeError):requeue_if_due(-1000,tmp_path,5,'qwen2')
