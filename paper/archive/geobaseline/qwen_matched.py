"""Run the masked GeoGuessr test and compare the complete Qwen and StreetCLIP scores."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from .io import file_sha256, load_json, load_prepared, save_csv
from .vlm_benchmark import atomic_json, export_report, load_config, load_run, prepare_run, run_worker
from .vlm_protocol import digest_json


SAMPLES = 7502
LABELS = 124
EVALUATED_LABELS = 111
MANIFEST = '9cbd8b70e8522b5aa4a20fba4fa7b2ecea855cf377f98e41ebb162a07f8a8040'
METRICS = ('top1_accuracy', 'top5_accuracy', 'macro_f1_supported')
STREETCLIP_HEADS = ('linear_ce', 'cosine_la_tau05')


def model_assets(config, model_path):
    index = load_json(model_path / 'model.safetensors.index.json')
    names = sorted(set(index['weight_map'].values()) | {
        'model.safetensors.index.json', 'config.json', 'preprocessor_config.json', 'tokenizer.json',
        'tokenizer_config.json', 'generation_config.json', 'chat_template.json',
    })
    assets = {}
    for name in names:
        file = model_path / name
        if Path(name).name != name or not file.is_file() or file.stat().st_size == 0:
            raise ValueError(f'Incomplete Qwen model asset: {name}')
        assets[name] = file.stat().st_size
    return {'repo_id': config['model_id'], 'revision': config['model_revision'], 'assets': assets}


def prefetch(config, model_path):
    from huggingface_hub import snapshot_download
    marker = model_path / 'download_complete.json'
    if marker.is_file():
        if load_json(marker) != model_assets(config, model_path):
            raise ValueError('Cached model does not match its download record')
        return
    snapshot_download(repo_id=config['model_id'], revision=config['model_revision'],
                      local_dir=model_path, token=False, max_workers=3,
                      allow_patterns=['*.safetensors', '*.json', '*.jinja', 'merges.txt', 'vocab.json'])
    atomic_json(marker, model_assets(config, model_path))


def streetclip_references(foundation):
    result = []
    for head in STREETCLIP_HEADS:
        runs = []
        for seed in (406, 407, 408):
            directory = foundation / 'streetclip' / head / f'seed_{seed}'
            metrics = load_json(directory / 'test' / 'metrics.json')
            if (metrics['samples'] != SAMPLES or metrics['evaluated_labels'] != EVALUATED_LABELS
                    or metrics['num_output_labels'] != LABELS or metrics['manifest_sha256'] != MANIFEST
                    or metrics['smoke_run'] or metrics['partial_evaluation']):
                raise ValueError(f'StreetCLIP test protocol mismatch: {directory}')
            runs.append(metrics)
        result.append({'model': 'StreetCLIP', 'classifier': head, 'runs': len(runs),
                       **{key: mean(m[key] for m in runs) for key in METRICS},
                       **{key + '_std': stdev(m[key] for m in runs) for key in METRICS}})
    return result


def compare(metrics, references, output):
    if (not metrics['complete'] or metrics['samples'] != SAMPLES or metrics['image_error_samples']
            or metrics['sample_limited'] or metrics['ui_retained'] or metrics['prompt_mode'] != 'constrained'
            or metrics['num_output_labels'] != LABELS or metrics['evaluated_labels'] != EVALUATED_LABELS
            or metrics['prepared_manifest_sha256'] != MANIFEST):
        raise RuntimeError('Full masked test comparison requires 7,502 images with no image errors.')
    qwen = {'model': 'Qwen3-VL-4B-Instruct', 'classifier': 'zero_shot_label_list', 'runs': 1,
            **{key: metrics[key] for key in METRICS}, **{key + '_std': None for key in METRICS}}
    rows = [qwen, *references]
    save_csv(output / 'comparison.csv', rows, list(qwen))
    atomic_json(output / 'complete.json', {
        'samples': SAMPLES, 'num_output_labels': LABELS, 'evaluated_labels': EVALUATED_LABELS,
        'manifest_sha256': MANIFEST, 'models': rows,
        'qwen_minus_streetclip_percentage_points': {
            row['classifier']: {key: 100 * (qwen[key] - row[key]) for key in METRICS} for row in references},
        'qwen_output_diagnostics': {key: metrics[key] for key in (
            'invalid_schema_samples', 'invalid_country_names', 'duplicate_prediction_samples')},
        'protocol': 'Same test and UI mask. Qwen uses 512x256 letterbox and native processor, '
                    'StreetCLIP uses its original 336x336 letterbox. Qwen is zero-shot, '
                    'StreetCLIP heads were trained on the train split. Macro-F1 over supported labels.',
    })


def prepare_single_gpu(data_root, output, config, prepared):
    """Publish the existing masked protocol with a single, immutable journal shard."""
    with TemporaryDirectory(prefix='.prepare_', dir=output.parent) as directory:
        stage = Path(directory) / 'run'
        spec = prepare_run(data_root, stage, config, prepared,
                           {'width': 512, 'height': 256, 'mask_ui': True})
        spec.pop('run_id')
        spec['workers'] = 1
        spec['implementation_choices'][-1] = 'FP16, SDPA, no quantization, one MIG 35 GB worker'
        spec['implementation_hashes'][Path(__file__).name] = file_sha256(__file__)
        spec['run_id'] = digest_json(spec)
        atomic_json(stage / 'vlm_run.json', spec)
        if output.exists():
            existing, images = load_run(output)
            if existing != spec or images != load_json(stage / 'images.json'):
                raise ValueError('Use a new output directory for a changed benchmark')
        else:
            stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prefetch', 'evaluate'])
    for name in ('config', 'model-path', 'prepared', 'foundation', 'data-root', 'output'):
        parser.add_argument('--' + name, type=Path, required=name in ('config', 'model-path'))
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == 'prefetch':
        prefetch(config, args.model_path)
        return
    if not all((args.prepared, args.foundation, args.data_root, args.output)):
        parser.error('evaluate requires prepared, foundation, data-root and output')
    if (config['profile'] != 'baseline_test_masked' or config['prompt_mode'] != 'constrained'
            or config['expected_classes'] != LABELS or config['sample_limit'] is not None):
        raise ValueError('Expected the full masked 124-label benchmark')
    if file_sha256(args.prepared / 'manifest.csv') != MANIFEST:
        raise ValueError('Wrong foundation manifest')
    labels, records, _, _ = load_prepared(args.prepared)
    test = [r for r in records if r['split'] == 'test']
    if len(labels) != LABELS or len(test) != SAMPLES or len({r['label'] for r in test}) != EVALUATED_LABELS:
        raise ValueError('Test split size or coverage changed')
    references = streetclip_references(args.foundation)
    if load_json(args.model_path / 'download_complete.json') != model_assets(config, args.model_path):
        raise ValueError('Pinned Qwen checkpoint is not ready')
    run = args.output / 'qwen'
    prepare_single_gpu(args.data_root, run, config, args.prepared)
    run_worker(args.data_root, run, str(args.model_path), time_budget_seconds=36000, log_every=100)
    compare(export_report(run), references, args.output)


if __name__ == '__main__':
    main()
