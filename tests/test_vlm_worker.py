import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'

import pytest
from PIL import Image
import torch

import geobaseline.vlm_benchmark as benchmark

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def worker_run(tmp_path, monkeypatch):
    data = tmp_path / 'images'
    for i, label in enumerate(['France', 'Germany', 'Japan', 'United States', 'Vietnam']):
        folder = data / label
        folder.mkdir(parents=True)
        for j in range(2):
            Image.new('RGB', (32, 32), (i * 40, j * 80, 100)).save(folder / f'{j}.png')
    config = json.loads((ROOT / 'configs/qwen_paper_all.json').read_text())
    config.update(expected_classes=5, expected_images=10)
    output = tmp_path / 'run'
    spec = benchmark.prepare_run(data, output, config)
    model_loads = []

    def fake_backend(config, rank, model_path):
        model_loads.append(rank)
        assert config['dtype'] == 'float16'
        return object(), SimpleNamespace(tokenizer=SimpleNamespace(padding_side='left'),
                                        image_processor=SimpleNamespace(to_dict=lambda: {'test_double': True}))

    monkeypatch.setattr(benchmark, 'load_backend', fake_backend)
    original_version = benchmark.importlib.metadata.version
    monkeypatch.setattr(benchmark.importlib.metadata, 'version',
                        lambda name: 'test-double' if name in {'transformers', 'accelerate'} else original_version(name))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda _: None)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda _: 'simulated T4 for control-flow test')
    monkeypatch.setenv('WORLD_SIZE', '2')
    return data, output, spec, model_loads


def test_two_shards_resume_after_interruption_without_duplicate_predictions(worker_run, monkeypatch):
    data, output, spec, loads = worker_run
    calls = []

    def generate(model, processor, images, prompt, max_new_tokens):
        assert all(isinstance(image, Image.Image) for image in images)
        assert all(name not in prompt for name in spec['labels'])
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError('simulated interruption')
        return [json.dumps({'predictions': spec['labels']}) for _ in images], [15] * len(images)

    monkeypatch.setattr(benchmark, 'generate_batch', generate)
    monkeypatch.setenv('LOCAL_RANK', '0')
    with pytest.raises(RuntimeError, match='simulated interruption'):
        benchmark.run_worker(data, output, time_budget_seconds=1000)
    prefix = (output / 'predictions.rank0.jsonl').read_bytes()
    assert len(prefix.splitlines()) == 1
    benchmark.run_worker(data, output, time_budget_seconds=1000)
    assert (output / 'predictions.rank0.jsonl').read_bytes().startswith(prefix)
    before = len(loads)
    benchmark.run_worker(data, output, time_budget_seconds=1000)
    assert len(loads) == before  # Completed shard does not load another model.
    monkeypatch.setenv('LOCAL_RANK', '1')
    benchmark.run_worker(data, output, time_budget_seconds=1000)
    metrics = benchmark.export_report(output)
    assert metrics['complete'] and metrics['samples'] == metrics['expected_samples'] == 10
    assert metrics['top5_accuracy'] == 1.0 and metrics['top1_accuracy'] == 0.2


def test_decode_error_stays_in_denominator(worker_run, monkeypatch):
    data, output, spec, _ = worker_run
    # Prepare a new run so the intentionally corrupt PNG's hash is in its manifest.
    image = data / 'France/0.png'
    image.write_bytes(b'not an image')
    other = output.parent / 'with_bad_image'
    spec = benchmark.prepare_run(data, other, spec['config'])
    monkeypatch.setattr(benchmark, 'generate_batch', lambda model, processor, images, prompt, max_new_tokens:
                        ([json.dumps({'predictions': spec['labels']})] * len(images), [15] * len(images)))
    for rank in range(2):
        monkeypatch.setenv('LOCAL_RANK', str(rank))
        benchmark.run_worker(data, other, time_budget_seconds=1000)
    metrics = benchmark.export_report(other)
    assert metrics['complete'] and metrics['samples'] == 10
    assert metrics['image_error_samples'] == 1 and metrics['top5_accuracy'] == 0.9
