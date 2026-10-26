import json
import io
from pathlib import Path
import zipfile

import pytest
import torch

import geobaseline.io
from geobaseline.preprocessing import PREPROCESSING_VERSION


ROOT = Path(__file__).resolve().parents[1]


def checkpoint(epoch, best_epoch, *, manifest='same-split', world_size=2):
    history = [{'epoch': i + 1, 'val_macro_f1_supported': 0.2 + 0.01 * i}
               for i in range(epoch + 1)]
    return {'epoch': epoch, 'best_score': history[best_epoch]['val_macro_f1_supported'],
            'bad_epochs': epoch - best_epoch,
            'history': history, 'labels': ['A', 'B'], 'manifest_sha256': manifest,
            'config': {'architecture': 'efficientnet_b0', 'epochs': 20, 'batch_size': 16},
            'preprocessing_version': PREPROCESSING_VERSION, 'world_size': world_size,
            'smoke_run': False, 'model': {'weight': torch.tensor([epoch])},
            'optimizer': {}, 'scheduler': {}, 'scaler': {}}


def save_pair(folder, last_epoch=16, best_epoch=15):
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint(last_epoch, best_epoch), folder / 'last.pt')
    torch.save(checkpoint(best_epoch, best_epoch), folder / 'best.pt')


@pytest.fixture
def resume_env(tmp_path, monkeypatch):
    monkeypatch.setattr(geobaseline.io, 'load_prepared',
                        lambda _: (['A', 'B'], [], [], {'manifest_sha256': 'same-split'}))
    code = tmp_path / 'code'
    (code / 'configs').mkdir(parents=True)
    (code / 'configs/t4x2.json').write_text('{"original": true}')
    incoming = tmp_path / 'input'
    incoming.mkdir()
    return {'RUN': tmp_path / 'working/run', 'CODE_DIR': code,
            'PREPARED': tmp_path / 'prepared', 'INPUT_ROOT_FOR_TEST': str(incoming)}


def execute_cell(env, *, last_pt=None, best_pt=None, checkpoint_dir=None):
    notebook = json.loads((ROOT / 'notebooks/kaggle_t4x2_resume.ipynb').read_text(encoding='utf-8'))
    cell = next(c for c in notebook['cells'] if ''.join(c['source']).startswith('# Cell 3b:'))
    source = ''.join(cell['source'])
    assert source == (ROOT / 'scripts/kaggle_resume_cell.py').read_text(encoding='utf-8')
    source = source.replace("Path('/kaggle/input')", 'Path(INPUT_ROOT_FOR_TEST)')
    source = source.replace("Path('/kaggle/working')", 'RUN.parent')
    for variable, path in [('LAST_PT', last_pt), ('BEST_PT', best_pt), ('CHECKPOINT_DIR', checkpoint_dir)]:
        if path is not None:
            source = source.replace(f'{variable} = None', f'{variable} = Path({str(path)!r})', 1)
    exec(compile(source, 'kaggle_resume_cell', 'exec'), env)


def test_resume_copies_both_and_recovers_original_config(resume_env):
    source = Path(resume_env['INPUT_ROOT_FOR_TEST']) / 'uploaded'
    save_pair(source)
    original = {name: (source / name).read_bytes() for name in ['last.pt', 'best.pt']}
    execute_cell(resume_env)
    assert resume_env['RESUME'] == resume_env['RUN'] / 'last.pt'
    assert json.loads(resume_env['CONFIG'].read_text())['batch_size'] == 16
    assert json.loads(resume_env['CONFIG'].read_text())['epochs'] == 20
    assert resume_env['RESUME_OPTIONS'] == ['--extend-epochs', '30', '--resume-patience', '5']
    assert torch.load(resume_env['RESUME'], weights_only=True)['epoch'] == 16
    assert torch.load(resume_env['RUN'] / 'best.pt', weights_only=True)['epoch'] == 15
    assert all((source / name).read_bytes() == value for name, value in original.items())


@pytest.mark.parametrize('layout', ['input_root', 'separate_inputs', 'inputs_named_like_files'])
def test_resume_finds_flat_and_separate_checkpoint_files(resume_env, layout):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    if layout == 'input_root':
        last_path, best_path = incoming / 'last.pt', incoming / 'best.pt'
    elif layout == 'separate_inputs':
        last_path, best_path = incoming / 'last-upload/last.pt', incoming / 'best-upload/best.pt'
    else:
        last_path, best_path = incoming / 'last.pt/last.pt', incoming / 'best.pt/best.pt'
    for path, state in [(last_path, checkpoint(16, 15)), (best_path, checkpoint(15, 15))]:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)
    original = {path: path.read_bytes() for path in [last_path, best_path]}
    execute_cell(resume_env)
    assert resume_env['last_path'] == last_path
    assert resume_env['best_path'] == best_path
    assert torch.load(resume_env['RESUME'], weights_only=True)['epoch'] == 16
    assert torch.load(resume_env['RUN'] / 'best.pt', weights_only=True)['epoch'] == 15
    assert all(path.read_bytes() == data for path, data in original.items())


@pytest.mark.parametrize('selection', ['directory', 'separate_paths'])
def test_resume_explicit_paths_resolve_multiple_uploads(resume_env, selection):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    selected = incoming / 'selected'
    save_pair(selected)
    save_pair(incoming / 'other')
    if selection == 'directory':
        execute_cell(resume_env, checkpoint_dir=selected)
    else:
        best_path = incoming / 'best-upload/best.pt'
        best_path.parent.mkdir()
        (selected / 'best.pt').rename(best_path)
        execute_cell(resume_env, last_pt=selected / 'last.pt', best_pt=best_path)
    assert resume_env['last_path'] == selected / 'last.pt'
    assert torch.load(resume_env['RESUME'], weights_only=True)['epoch'] == 16


def test_resume_prefers_best_next_to_selected_last(resume_env):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    selected = incoming / 'selected'
    save_pair(selected)
    other = incoming / 'unrelated'
    other.mkdir()
    torch.save(checkpoint(12, 12, manifest='other-run'), other / 'best.pt')
    execute_cell(resume_env)
    assert resume_env['best_path'] == selected / 'best.pt'


def test_resume_accepts_separate_dataset_directories_as_explicit_paths(resume_env):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST']) / 'datasets/phcthin701'
    last_dir, best_dir = incoming / 'last-pt', incoming / 'best-pt'
    (last_dir / 'nested').mkdir(parents=True)
    (best_dir / 'nested').mkdir(parents=True)
    torch.save(checkpoint(16, 15), last_dir / 'nested/last.pt')
    torch.save(checkpoint(15, 15), best_dir / 'nested/best.pt')
    execute_cell(resume_env, last_pt=last_dir, best_pt=best_dir)
    assert torch.load(resume_env['RESUME'], weights_only=True)['epoch'] == 16
    assert torch.load(resume_env['RUN'] / 'best.pt', weights_only=True)['epoch'] == 15


def extract_checkpoint(folder, state, flat=False):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(buffer) as archive:
        for name in archive.namelist():
            relative = Path(*Path(name).parts[1:]) if flat else Path(name)
            target = folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))


@pytest.mark.parametrize('flat,explicit', [(False, False), (True, True)])
def test_resume_rebuilds_auto_extracted_torch_checkpoint_datasets(resume_env, flat, explicit):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    last_dir, best_dir = incoming / 'last-pt', incoming / 'best-pt'
    extract_checkpoint(last_dir, checkpoint(16, 15), flat=flat)
    extract_checkpoint(best_dir, checkpoint(15, 15), flat=flat)
    originals = {path: path.read_bytes() for path in incoming.rglob('*') if path.is_file()}
    assert not list(incoming.rglob('*.pt'))
    options = {'last_pt': last_dir, 'best_pt': best_dir} if explicit else {}
    execute_cell(resume_env, **options)
    last = torch.load(resume_env['RESUME'], weights_only=True)
    best = torch.load(resume_env['RUN'] / 'best.pt', weights_only=True)
    assert last['epoch'] == 16 and best['epoch'] == 15
    assert torch.equal(last['model']['weight'], torch.tensor([16]))
    assert last['bad_epochs'] == 1
    assert last['history'] == checkpoint(16, 15)['history']
    assert all(path.read_bytes() == contents for path, contents in originals.items())
    assert resume_env['RESUME_OPTIONS'] == ['--extend-epochs', '30', '--resume-patience', '5']


def test_resume_does_not_guess_between_two_extracted_checkpoints(resume_env):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    last_dir, best_dir = incoming / 'last-pt', incoming / 'best-pt'
    extract_checkpoint(last_dir / 'one', checkpoint(16, 15))
    extract_checkpoint(last_dir / 'two', checkpoint(18, 18))
    extract_checkpoint(best_dir, checkpoint(15, 15))
    with pytest.raises(RuntimeError, match='Nhiều checkpoint đã giải nén'):
        execute_cell(resume_env, last_pt=last_dir, best_pt=best_dir)
    assert not resume_env['RUN'].exists()


@pytest.mark.parametrize('last_name,best_name', [
    ('LAST.PT', 'BEST.PT'), ('last (1).pt', 'best (1).pt'), ('last.pth', 'best.pth'),
    ('model.pt', 'model.pt')])
def test_resume_discovers_upload_names_and_dataset_role_hints(resume_env, last_name, best_name):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    last_dir, best_dir = incoming / 'last-pt', incoming / 'best-pt'
    last_dir.mkdir()
    best_dir.mkdir()
    torch.save(checkpoint(16, 15), last_dir / last_name)
    torch.save(checkpoint(15, 15), best_dir / best_name)
    execute_cell(resume_env)
    assert torch.load(resume_env['RESUME'], weights_only=True)['epoch'] == 16
    assert torch.load(resume_env['RUN'] / 'best.pt', weights_only=True)['epoch'] == 15


def test_resume_finds_files_uploaded_under_working(resume_env):
    uploaded = resume_env['RUN'].parent / 'uploads'
    save_pair(uploaded)
    execute_cell(resume_env)
    assert resume_env['last_path'] == uploaded / 'last.pt'


def test_missing_checkpoint_reports_real_inventory_before_training(resume_env, capsys):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    (incoming / 'readme.txt').write_text('no checkpoint mounted')
    with pytest.raises(RuntimeError, match='0 file last.pt'):
        execute_cell(resume_env)
    report = json.loads((resume_env['RUN'].parent / 'checkpoint_inventory.json').read_text(encoding='utf-8'))
    assert report['checkpoints'] == []
    assert str(incoming / 'readme.txt') in report['other_files_sample']
    log = capsys.readouterr().out
    assert 'checkpoint_inventory.json' in log
    assert json.dumps(str(incoming / 'readme.txt'), ensure_ascii=False) in log
    assert not resume_env['RUN'].exists()


def test_resume_separate_inputs_still_require_same_run(resume_env):
    incoming = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    (incoming / 'last-upload').mkdir()
    (incoming / 'best-upload').mkdir()
    torch.save(checkpoint(16, 15), incoming / 'last-upload/last.pt')
    torch.save(checkpoint(15, 15, manifest='other-run'), incoming / 'best-upload/best.pt')
    with pytest.raises(ValueError, match='manifest_sha256'):
        execute_cell(resume_env)
    assert not resume_env['RUN'].exists()


def test_resume_preserves_newer_working_progress(resume_env):
    save_pair(Path(resume_env['INPUT_ROOT_FOR_TEST']) / 'uploaded')
    save_pair(resume_env['RUN'], last_epoch=18, best_epoch=18)
    execute_cell(resume_env)
    assert torch.load(resume_env['RESUME'], weights_only=True)['epoch'] == 18
    assert torch.load(resume_env['RUN'] / 'best.pt', weights_only=True)['epoch'] == 18


@pytest.mark.parametrize('field,value,error', [
    ('manifest_sha256', 'different-split', 'Split'),
    ('world_size', 1, 'world_size'),
    ('smoke_run', True, 'smoke'),
])
def test_resume_rejects_incompatible_before_copy(resume_env, field, value, error):
    source = Path(resume_env['INPUT_ROOT_FOR_TEST']) / 'uploaded'
    save_pair(source)
    state = torch.load(source / 'last.pt', weights_only=True)
    state[field] = value
    torch.save(state, source / 'last.pt')
    with pytest.raises(ValueError, match=error):
        execute_cell(resume_env)
    assert not resume_env['RUN'].exists()
    assert json.loads((resume_env['CODE_DIR'] / 'configs/t4x2.json').read_text()) == {'original': True}


def test_resume_repairs_interruption_between_last_and_best_saves(resume_env):
    source = Path(resume_env['INPUT_ROOT_FOR_TEST']) / 'uploaded'
    save_pair(source, last_epoch=17, best_epoch=16)
    torch.save(checkpoint(17, 17), source / 'last.pt')
    execute_cell(resume_env)
    assert torch.load(resume_env['RUN'] / 'best.pt', weights_only=True)['epoch'] == 17
    assert torch.load(source / 'best.pt', weights_only=True)['epoch'] == 16


def test_resume_requires_disambiguation_for_multiple_uploads(resume_env):
    base = Path(resume_env['INPUT_ROOT_FOR_TEST'])
    save_pair(base / 'one')
    save_pair(base / 'two')
    with pytest.raises(RuntimeError, match='CHECKPOINT_DIR'):
        execute_cell(resume_env)
    assert not resume_env['RUN'].exists()


def test_resume_accepts_original_best_after_extension(resume_env):
    source = Path(resume_env['INPUT_ROOT_FOR_TEST']) / 'uploaded'
    save_pair(source, last_epoch=21, best_epoch=15)
    state = torch.load(source / 'last.pt', weights_only=True)
    state['config'].update(epochs=30, patience=5)
    torch.save(state, source / 'last.pt')
    execute_cell(resume_env)
    assert json.loads(resume_env['CONFIG'].read_text())['epochs'] == 30
    assert torch.load(resume_env['RUN'] / 'best.pt', weights_only=True)['config']['epochs'] == 20


def test_resume_rejects_different_model_config(resume_env):
    source = Path(resume_env['INPUT_ROOT_FOR_TEST']) / 'uploaded'
    save_pair(source)
    state = torch.load(source / 'best.pt', weights_only=True)
    state['config']['batch_size'] = 32
    torch.save(state, source / 'best.pt')
    with pytest.raises(ValueError, match='cấu hình'):
        execute_cell(resume_env)
    assert not resume_env['RUN'].exists()


def test_notebook_embeds_exact_trainer_and_compiles(tmp_path):
    import ast
    notebook = json.loads((ROOT / 'notebooks/kaggle_t4x2_resume.ipynb').read_text(encoding='utf-8'))
    code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert len(code) == 8
    for source in code:
        ast.parse(source)
    update = next(source for source in code if source.startswith('# Cell 2b:'))
    (tmp_path / 'geobaseline').mkdir()
    exec(compile(update, 'trainer_update', 'exec'), {'CODE_DIR': tmp_path})
    for name in ['geobaseline/resume.py', 'geobaseline/train.py', 'geobaseline/checkpoint_archive.py']:
        assert (tmp_path / name).read_text(encoding='utf-8') == (ROOT / name).read_text(encoding='utf-8')
    training = next(source for source in code if source.startswith('# Cell 4:'))
    commands = []
    config = tmp_path / 'configs/t4x2.json'
    config.parent.mkdir()
    config.write_text('{}')
    exec(compile(training, 'train_cell', 'exec'), {
        'CODE_DIR': tmp_path, 'sys': __import__('sys'), 'DATA_ROOT': 'images', 'PREPARED': 'prepared',
        'RUN': 'run', 'RESUME': 'run/last.pt',
        'RESUME_OPTIONS': ['--extend-epochs', '30', '--resume-patience', '5'], 'run': commands.append})
    assert commands[0][-6:] == ['--resume', 'run/last.pt', '--extend-epochs', '30', '--resume-patience', '5']


def test_input_discovery_finds_extracted_inputs_without_walking_images(tmp_path):
    images = tmp_path / 'images/compressed_dataset'
    for country in ['Japan', 'Vietnam', 'United States']:
        (images / country).mkdir(parents=True)
    code = tmp_path / 'code'
    (code / 'geobaseline').mkdir(parents=True)
    (code / 'geobaseline/train.py').touch()
    prepared = tmp_path / 'splits'
    prepared.mkdir()
    (prepared / 'manifest.csv').touch()
    (prepared / 'summary.json').touch()
    source = (ROOT / 'scripts/kaggle_find_inputs.py').read_text(encoding='utf-8')
    source = source.replace("os.walk('/kaggle/input')", 'os.walk(INPUT_ROOT_FOR_TEST)')
    env = {'INPUT_ROOT_FOR_TEST': str(tmp_path)}
    exec(compile(source, 'find_inputs', 'exec'), env)
    assert env['choose_input']('CODE_SOURCE') == code
    assert env['choose_input']('DATA_ROOT') == images
    assert env['choose_input']('PREPARED_SOURCE') == prepared
    env['input_candidates']['CODE_SOURCE'].append(tmp_path / 'other')
    with pytest.raises(RuntimeError, match='CODE_SOURCE'):
        env['choose_input']('CODE_SOURCE')


@pytest.fixture
def input_selector(tmp_path):
    notebook = json.loads((ROOT / 'notebooks/kaggle_t4x2_resume.ipynb').read_text(encoding='utf-8'))
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if cell['cell_type'] == 'code' and ''.join(cell['source']).startswith('# Cell 1:'))
    assert source == (ROOT / 'scripts/kaggle_find_inputs.py').read_text(encoding='utf-8')
    source = source.replace("os.walk('/kaggle/input')", 'os.walk(INPUT_ROOT_FOR_TEST)')
    env = {'INPUT_ROOT_FOR_TEST': str(tmp_path)}
    exec(compile(source, 'input_selector', 'exec'), env)
    return env


@pytest.mark.parametrize('name', ['CODE_SOURCE', 'DATA_ROOT', 'PREPARED_SOURCE'])
def test_missing_manual_path_falls_back_to_unique_discovered_input(input_selector, tmp_path, capsys, name):
    actual = tmp_path / 'datasets/phcthin701/baseline-v2'
    actual.mkdir(parents=True)
    typo = actual.with_name('baseline_v2')
    input_selector['input_candidates'][name] = [actual]
    assert input_selector['choose_input'](name, typo) == actual
    log = capsys.readouterr().out
    assert str(typo) in log and str(actual) in log


def test_valid_manual_input_is_preserved(input_selector, tmp_path):
    selected, other = tmp_path / 'selected', tmp_path / 'other'
    selected.mkdir()
    other.mkdir()
    input_selector['input_candidates']['CODE_SOURCE'] = [other]
    assert input_selector['choose_input']('CODE_SOURCE', selected) == selected


def test_missing_manual_path_does_not_guess_between_multiple_inputs(input_selector, tmp_path):
    input_selector['input_candidates']['CODE_SOURCE'] = [tmp_path / 'one', tmp_path / 'two']
    with pytest.raises(FileNotFoundError, match='Cell 1'):
        input_selector['choose_input']('CODE_SOURCE', tmp_path / 'baseline_v2')


def test_missing_explicit_split_does_not_silently_prepare_another_split(input_selector, tmp_path):
    with pytest.raises(FileNotFoundError, match='PREPARED_SOURCE'):
        input_selector['choose_input']('PREPARED_SOURCE', tmp_path / 'missing', required=False)
