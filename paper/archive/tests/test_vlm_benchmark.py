import json
from pathlib import Path

from PIL import Image
import pytest

from geobaseline.prepare import prepare
from geobaseline.vlm_benchmark import (collect_images, completed_rows, export_report,
                                     load_run, prepare_run)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / 'images'
    for index, label in enumerate(['France', 'Germany', 'Japan', 'United States', 'Vietnam']):
        folder = root / label
        folder.mkdir(parents=True)
        for image_index in range(3):
            Image.new('RGB', (64, 32), (index * 40, image_index * 60, 128)).save(folder / f'{image_index}.png')
    return root


def config(**kwargs):
    return json.loads((ROOT / 'configs/qwen_paper_all.json').read_text()) | {
        'expected_classes': 5, 'expected_images': 15} | kwargs


def prediction(spec, row, text=None):
    return {**row, 'run_id': spec['run_id'], 'raw_output': text or json.dumps({'predictions': spec['labels']}),
            'error': None, 'output_tokens': 15}


def write_predictions(output, spec, images, indices):
    for rank in range(2):
        with (output / f'predictions.rank{rank}.jsonl').open('w', encoding='utf-8') as handle:
            for index in indices:
                if index % 2 == rank:
                    handle.write(json.dumps(prediction(spec, images[index])) + '\n')


def test_paper_profile_keeps_duplicate_and_rejects_changed_protocol(dataset, tmp_path):
    source = dataset / 'France/0.png'
    (dataset / 'France/duplicate.png').write_bytes(source.read_bytes())
    labels, rows = collect_images(dataset)
    assert len(labels) == 5 and len(rows) == 16
    output = tmp_path / 'run'
    cfg = config(expected_images=16)
    spec = prepare_run(dataset, output, cfg)
    assert spec['geometry'] is None and spec['expected_samples'] == 16
    assert spec['exact_reproduction'] is False
    assert prepare_run(dataset, output, cfg) == spec
    with pytest.raises(ValueError, match='differs'):
        prepare_run(dataset, output, cfg | {'prompt_mode': 'constrained'})
    assert load_run(output)[0] == spec


def test_partial_report_and_resume_count_every_image_once(dataset, tmp_path):
    output = tmp_path / 'run'
    spec = prepare_run(dataset, output, config())
    _, images = load_run(output)
    write_predictions(output, spec, images, range(4))
    report = export_report(output)
    assert report['samples'] == 4 and not report['complete']
    assert report['matches_published_task_scope'] is False
    write_predictions(output, spec, images, range(15))
    report = export_report(output)
    assert report['samples'] == 15 and report['complete']
    assert report['top5_accuracy'] == 1.0
    assert report['top1_accuracy'] == 0.2
    assert (output / 'predictions.csv').is_file()


def test_manifest_detects_image_changes_and_mixed_run_predictions(dataset, tmp_path):
    output = tmp_path / 'run'
    spec = prepare_run(dataset, output, config())
    _, images = load_run(output)
    bad = prediction(spec, images[0]) | {'run_id': 'another-model'}
    (output / 'predictions.rank0.jsonl').write_text(json.dumps(bad) + '\n')
    with pytest.raises(ValueError, match='does not belong'):
        completed_rows(output, spec, images)
    Image.new('RGB', (64, 32), 'white').save(dataset / images[0]['relative_path'])
    with pytest.raises(ValueError, match='differs'):
        prepare_run(dataset, output, config())


def test_paired_profile_uses_only_independent_test_and_exact_geometry(dataset, tmp_path):
    prepared = tmp_path / 'prepared'
    summary = prepare(dataset, prepared, expected_classes=5, workers=1)
    output = tmp_path / 'run'
    spec = prepare_run(dataset, output, config(profile='baseline_test_masked'), prepared,
                       {'width': 512, 'height': 256, 'mask_ui': True})
    _, rows = load_run(output)
    assert len(rows) == summary['split_counts']['test'] == 5
    assert spec['prepared_manifest_sha256'] == summary['manifest_sha256']
    assert spec['geometry'] == {'width': 512, 'height': 256, 'mask_ui': True}
    with pytest.raises(ValueError, match='requires prepared'):
        prepare_run(dataset, tmp_path / 'other', config(profile='baseline_test_masked'))


def test_sample_limit_cannot_be_confused_with_full_benchmark(dataset, tmp_path):
    output = tmp_path / 'run'
    spec = prepare_run(dataset, output, config(sample_limit=2))
    _, rows = load_run(output)
    write_predictions(output, spec, rows, range(2))
    report = export_report(output)
    assert report['complete'] and report['sample_limited']
    assert report['full_scope_samples'] == 15 and not report['matches_published_task_scope']


def test_notebook_embeds_current_sources_and_has_no_outputs():
    import ast
    notebook = json.loads((ROOT / 'notebooks/kaggle_qwen3vl_paper_eval.ipynb').read_text(encoding='utf-8'))
    code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert len(code) == 6
    for source in code:
        ast.parse(source)
    tree = ast.parse(code[0])
    embedded = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'BUNDLED_SOURCES' for t in node.targets))
    for name, source in ast.literal_eval(embedded).items():
        assert source == (ROOT / name).read_text(encoding='utf-8')
    assert all(not cell.get('outputs') for cell in notebook['cells'] if cell['cell_type'] == 'code')
