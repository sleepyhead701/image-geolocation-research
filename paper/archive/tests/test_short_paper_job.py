import pytest

from geofusion.paper_campaign import MANIFEST
from geofusion.short_paper_job import project_conflicts, validate
from geofusion.streetclip_zeroshot_probe import project_runtime


def config(tmp_path):
    return {"root": str(tmp_path), "pipeline": "streetclip_zeroshot", "walltime_hours": 20,
            "execution_budget_seconds": 18 * 3600, "automatic_requeue": False,
            "admission_budget_hours": 18,
            "automatic_next_job": False, "dependency": None, "manifest_sha256": MANIFEST,
            **{k: str(tmp_path / k) for k in ("source", "output", "data_root", "prepared", "models_root")}}


@pytest.mark.parametrize("field,value", [("walltime_hours", 21), ("automatic_requeue", True),
                                        ("automatic_next_job", True), ("dependency", "afterany:123")])
def test_short_job_rejects_old_bulk_policy(tmp_path, field, value):
    c = config(tmp_path)
    validate(c)
    c[field] = value
    with pytest.raises(ValueError):
        validate(c)


def test_shared_account_jobs_are_not_treated_as_our_project(tmp_path):
    root = tmp_path / "our_project"
    own = f"JobId=3 JobName=ours JobState=RUNNING Command={root}/projects/current/run.sbatch "
    other = f"JobId=2 JobName=gpu.sbatch JobState=RUNNING Command={tmp_path}/someone_else/gpu.sbatch "
    active = f"JobId=1 JobName=phuc_train JobState=RUNNING Command={root}/projects/lt/run.sbatch "
    assert project_conflicts([own, other], root, "3") == []
    assert [x["job_id"] for x in project_conflicts([own, other, active], root, "3")] == ["1"]


def test_timing_admission_is_conservative_and_uses_real_sample_count():
    result = project_runtime(8, 64)
    assert result == 8 / 64 * 7504 * 8 + 1800
    assert result < 18 * 3600
    assert project_runtime(1000, 64) > 18 * 3600
    with pytest.raises(ValueError):
        project_runtime(0, 64)
