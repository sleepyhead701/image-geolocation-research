from datetime import datetime
import sys
import pytest

from geofusion.recent_paper_short_job import forecast_seconds, recent_project_completions, validate
from geofusion.recent_paper_probe import validation_rows
from geofusion.paper_campaign import MANIFEST


def test_forecast_uses_slow_tail_and_rejects_partial_or_invalid_timing():
    seconds = [1.] * 60 + [3., 4., 5., 6.]
    assert forecast_seconds(seconds) == 3. * 7504 * 2 + 1800
    for invalid in ([1.] * 2, [float('nan')] * 64, [0.] * 64):
        with pytest.raises(ValueError):
            forecast_seconds(invalid)


def test_cooldown_catches_recent_own_completion_and_ignores_shared_account_jobs():
    root = '/allocated/project'
    rows = '\n'.join([
        f'1|phuc_streetclip_zs|2026-12-09T15:00:00|COMPLETED|{root}/projects/zs',
        '2|gpu.sbatch|2026-12-09T16:59:00|COMPLETED|/other/person',
        f'3|phuc_old|2026-12-09T12:00:00|COMPLETED|{root}',
        f'4|phuc_current|Unknown|RUNNING|{root}',
    ])
    assert [x['job_id'] for x in recent_project_completions(rows, root, '4', datetime(2026, 12, 9, 17))] == ['1']


def test_validation_timing_includes_large_images_without_using_test():
    rows = [{'split': 'val', 'width': i + 1, 'height': 2, 'relative_path': str(i)} for i in range(100)]
    rows.append({'split': 'test', 'width': 999, 'height': 999, 'relative_path': 'test'})
    selected = validation_rows(rows)
    assert len(selected) == 64 and len({r['relative_path'] for r in selected}) == 64
    assert all(r['split'] == 'val' for r in selected)
    assert selected[-1]['relative_path'] == '99'


def configuration(tmp_path):
    return {'root': str(tmp_path), 'pipeline': 'plonk_and_gaea', 'tasks': [{'key': 'plonk'}, {'key': 'gaea'}],
         'manifest_sha256': MANIFEST, 'test_samples': 7504, 'walltime_hours': 20,
         'execution_budget_seconds': 18 * 3600, 'automatic_requeue': False,
         'automatic_next_job': False, 'dependency': None, 'minimum_break_hours': 4,
         **{k: str(tmp_path / k) for k in ('source', 'output', 'prepared', 'data_root', 'python')}}


def test_configuration_forbids_extra_pipelines_and_requeue(tmp_path):
    c = configuration(tmp_path)
    validate(c)
    validate({**c, 'pipeline': 'plonk_short', 'tasks': [{'key': 'plonk'}]})
    for key, value in [('execution_budget_seconds', 19 * 3600), ('automatic_requeue', True), ('dependency', 'afterany:1')]:
        modified = {**c, key: value}
        with pytest.raises(ValueError):
            validate(modified)


def test_owned_venv_can_link_to_system_python(tmp_path):
    binary = tmp_path / 'venv/bin/python'
    binary.parent.mkdir(parents=True)
    try:
        binary.symlink_to(sys.executable)
    except OSError:
        pytest.skip('Symbolic links unavailable on this host')
    c = {**configuration(tmp_path), 'python': str(binary)}
    validate(c)
    with pytest.raises(ValueError):
        validate({**c, 'python': sys.executable})
