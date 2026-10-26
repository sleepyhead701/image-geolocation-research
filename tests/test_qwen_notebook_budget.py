"""Regression checks for Kaggle's session-wide timeout, including setup time."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def notebook_code():
    notebook = json.loads((ROOT / 'notebooks/kaggle_qwen3vl_paper_eval.ipynb').read_text(encoding='utf-8'))
    return [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']


def namespace_at(elapsed):
    tree = ast.parse(notebook_code()[0])
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'remaining_worker_seconds')
    namespace = {'time': SimpleNamespace(monotonic=lambda: elapsed), 'SESSION_STARTED': 0,
                 'TIME_BUDGET_SECONDS': 9 * 3600, 'SESSION_BUDGET_SECONDS': 11 * 3600}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<notebook budget>', 'exec'), namespace)
    return namespace


@pytest.mark.parametrize('setup_seconds,expected_worker_seconds', [
    (0, 32400), (3600, 32400), (9184, 30416),
    (36000, 3600), (39600, 0), (43200, 0),
])
def test_setup_time_cannot_push_worker_past_session_deadline(setup_seconds, expected_worker_seconds):
    namespace = namespace_at(setup_seconds)
    budget = namespace['remaining_worker_seconds']()
    assert budget == expected_worker_seconds
    if budget:
        assert setup_seconds + budget <= 11 * 3600


@pytest.mark.parametrize('elapsed,should_run', [(9184, True), (39560, False), (43200, False)])
def test_worker_receives_remaining_budget_and_skips_when_expired(elapsed, should_run):
    namespace = namespace_at(elapsed)
    calls = []
    namespace.update(MODEL_PATH='model-snapshot', sys=SimpleNamespace(executable='python'),
                     DATA_ROOT='images', RUN='run',
                     run=lambda args, check: calls.append((args, check)) or 0)
    exec(compile(notebook_code()[3], '<notebook worker cell>', 'exec'), namespace)
    assert bool(calls) == should_run
    if calls:
        args, check = calls[0]
        assert args[args.index('--time-budget-seconds') + 1] == 30416
        assert check is False


def test_time_fix_preserves_original_embedded_inference_implementation():
    before_path = ROOT / 'artifacts/qwen_paper_notebook_before_time_fix.ipynb'
    if not before_path.exists():
        pytest.skip('Original notebook snapshot is retained in the authoring workspace only.')
    before = json.loads(before_path.read_text(encoding='utf-8'))
    before_code = next(''.join(cell['source']) for cell in before['cells'] if cell['cell_type'] == 'code')

    def sources(code):
        assignment = next(node for node in ast.parse(code).body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'BUNDLED_SOURCES'
                                  for target in node.targets))
        return ast.literal_eval(assignment.value)

    assert sources(before_code) == sources(notebook_code()[0])


def test_resume_notebook_requires_existing_predictions_before_model_download():
    safe = json.loads((ROOT / 'notebooks/kaggle_qwen3vl_paper_eval_safe_resume.ipynb').read_text(encoding='utf-8'))
    code = [''.join(cell['source']) for cell in safe['cells'] if cell['cell_type'] == 'code']
    assert 'REQUIRE_RESUME = True' in code[0]
    assert 'if REQUIRE_RESUME and not (RUN /' in code[1]
    assert code[2].index('if REQUIRE_RESUME and not already_done:') < code[2].index('snapshot_download(')
