"""Resumable Qwen3-VL country evaluation; two independent T4 replicas."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')

from .io import file_sha256, load_json, load_prepared
from .vlm_protocol import (AUTHOR_REPOSITORY, AUTHOR_REPOSITORY_REVISION, PAPER_URL,
                           PROTOCOL_VERSION, build_prompt, digest_json, parse_predictions,
                           read_journal, summarize_predictions)

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
CONFIG_KEYS = {'profile', 'prompt_mode', 'model_id', 'model_revision', 'dtype', 'batch_size',
               'max_new_tokens', 'processor_max_pixels', 'expected_classes', 'expected_images',
               'sample_limit', 'seed'}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def load_config(path):
    config = load_json(path)
    if set(config) != CONFIG_KEYS:
        raise ValueError(f'Config keys differ: {set(config) ^ CONFIG_KEYS}')
    if config['profile'] not in {'paper_all_raw', 'baseline_test_masked'}:
        raise ValueError('Unknown evaluation profile.')
    if config['prompt_mode'] not in {'unconstrained', 'constrained'}:
        raise ValueError('Unknown prompting mode.')
    for key in ['batch_size', 'max_new_tokens', 'expected_classes', 'expected_images']:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    for key in ['sample_limit', 'processor_max_pixels']:
        if config[key] is not None and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f'{key} must be null or a positive integer.')
    if config['dtype'] != 'float16':
        raise ValueError('This Kaggle T4 runner uses float16, without quantization.')
    if not config['model_revision'] or config['model_revision'] == 'main':
        raise ValueError('Pin an immutable model revision for resumable evaluation.')
    return config


def collect_images(data_root):
    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)
    rows, labels = [], []
    for folder in sorted(path for path in data_root.iterdir() if path.is_dir()):
        images = sorted(path for path in folder.rglob('*')
                        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            continue
        labels.append(folder.name)
        rows.extend({'relative_path': path.relative_to(data_root).as_posix(), 'label': folder.name}
                    for path in images)
    return labels, rows


def prepare_run(data_root, output, config, prepared=None, baseline_config=None):
    output = Path(output)
    labels, all_rows = collect_images(data_root)
    if len(labels) != config['expected_classes'] or len(all_rows) != config['expected_images']:
        raise ValueError(f'Expected {config["expected_classes"]} labels/{config["expected_images"]} raw images, '
                         f'found {len(labels)}/{len(all_rows)}. Do not silently change the benchmark.')
    prepared_sha, geometry = None, None
    if config['profile'] == 'paper_all_raw':
        rows = all_rows  # Retain the original duplicate, matching the 49,997-image evaluation.
    else:
        if prepared is None or baseline_config is None:
            raise ValueError('baseline_test_masked requires prepared split and the original baseline config.')
        prepared_labels, records, _, summary = load_prepared(prepared)
        if labels != prepared_labels:
            raise ValueError('Prepared country labels differ from the image folders.')
        rows = [{'relative_path': row['relative_path'], 'label': row['label'], 'expected_sha256': row['sha256']}
                for row in records if row['split'] == 'test']
        prepared_sha = summary['manifest_sha256']
        geometry = {key: baseline_config[key] for key in ['width', 'height', 'mask_ui']}
        if geometry['mask_ui'] is not True:
            raise ValueError('baseline_test_masked expects the masked baseline; use its original config.')
    full_scope_samples = len(rows)
    if config['sample_limit'] is not None:
        rows = rows[:config['sample_limit']]
    if not rows:
        raise ValueError('No evaluation images.')
    for index, row in enumerate(rows):
        row['index'] = index
        row['sha256'] = file_sha256(Path(data_root) / row['relative_path'])
        expected = row.pop('expected_sha256', row['sha256'])
        if row['sha256'] != expected:
            raise ValueError(f'Image bytes differ from the prepared split: {row["relative_path"]}')
        if index == 0 or (index + 1) % 5000 == 0:
            print(f'Hashed {index + 1}/{len(rows)} images', flush=True)
    spec = {'protocol_version': PROTOCOL_VERSION, 'config': config, 'labels': labels,
            'prompt': build_prompt(labels, config['prompt_mode']), 'geometry': geometry,
            'manifest_sha256': digest_json(rows), 'prepared_manifest_sha256': prepared_sha,
            'raw_dataset_samples': len(all_rows), 'full_scope_samples': full_scope_samples,
            'expected_samples': len(rows), 'workers': 2,
            'implementation_hashes': {name: file_sha256(Path(__file__).with_name(name))
                                      for name in ['vlm_protocol.py', 'vlm_benchmark.py', 'preprocessing.py']},
            'paper_url': PAPER_URL, 'author_repository': AUTHOR_REPOSITORY,
            'author_repository_revision_checked': AUTHOR_REPOSITORY_REVISION,
            'exact_reproduction': False,
            'unreported_author_settings': ['verbatim prompt', 'model revision', 'precision/hardware',
                                          'max_new_tokens', 'processor pixel limits', 'evaluation code'],
            'implementation_choices': ['Our prompt follows section 3.1; original prompt not released',
                                       'Strict JSON object with exactly five strings; no JSON repair',
                                       'Whitespace trim + case-insensitive exact label matching',
                                       'Filter invalid names before computing Top-k; do not expand aliases',
                                       'Duplicate predictions retain their rank positions',
                                       'FP16, SDPA, no quantization, one model replica per T4']}
    spec['run_id'] = digest_json(spec)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'vlm_run.json'
    if destination.exists():
        if load_json(destination) != spec:
            raise ValueError('Existing evaluation differs in model/prompt/data/protocol. Use a new output directory.')
        existing = load_json(output / 'images.json')
        if existing != rows:
            raise ValueError('Stored evaluation manifest differs.')
    else:
        if any(output.iterdir()):
            raise ValueError('Evaluation output is not empty and has no vlm_run.json.')
        atomic_json(output / 'images.json', rows)
        atomic_json(destination, spec)
    print(json.dumps({'run_id': spec['run_id'], 'profile': config['profile'], 'samples': len(rows),
                      'ui_retained': geometry is None, 'exact_reproduction': False}), flush=True)
    return spec


def load_run(output):
    output = Path(output)
    spec, images = load_json(output / 'vlm_run.json'), load_json(output / 'images.json')
    without_id = {key: value for key, value in spec.items() if key != 'run_id'}
    if digest_json(without_id) != spec['run_id'] or digest_json(images) != spec['manifest_sha256']:
        raise ValueError('Evaluation metadata/manifest was modified.')
    if any(file_sha256(Path(__file__).with_name(name)) != value
           for name, value in spec['implementation_hashes'].items()):
        raise ValueError('Evaluation implementation changed. Use the same source for resume or create a new run.')
    return spec, images


def completed_rows(output, spec, images, repair_rank=None):
    rows, seen = [], set()
    for rank in range(spec['workers']):
        path = Path(output) / f'predictions.rank{rank}.jsonl'
        for row in read_journal(path, repair=rank == repair_rank):
            index = row.get('index')
            if type(index) is not int or index < 0 or index >= len(images) or index % spec['workers'] != rank:
                raise ValueError(f'Invalid prediction index/shard in {path}')
            if index in seen:
                raise ValueError(f'Duplicate prediction index {index}')
            expected = images[index]
            if (row.get('run_id') != spec['run_id'] or row.get('sha256') != expected['sha256']
                    or row.get('relative_path') != expected['relative_path'] or row.get('label') != expected['label']):
                raise ValueError(f'Prediction does not belong to this evaluation: {path}, index={index}')
            seen.add(index)
            rows.append(row)
    return sorted(rows, key=lambda row: row['index'])


def generate_batch(model, processor, images, prompt, max_new_tokens):
    import torch
    from transformers import GenerationConfig
    # No filename, label or path is placed in the model's messages.
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text] * len(images), images=images, padding=True, return_tensors='pt')
    inputs = inputs.to(model.device)
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                                  repetition_penalty=1.0, use_cache=True,
                                  eos_token_id=model.generation_config.eos_token_id,
                                  pad_token_id=processor.tokenizer.pad_token_id,
                                  bos_token_id=model.generation_config.bos_token_id)
    with torch.inference_mode():
        tokens = model.generate(**inputs, generation_config=generation)
    trimmed = tokens[:, inputs['input_ids'].shape[1]:]
    outputs = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return outputs, [int(row.numel()) for row in trimmed]


def load_backend(config, rank, model_path=None):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    source = model_path or config['model_id']
    kwargs = {} if model_path else {'revision': config['model_revision']}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        source, dtype=torch.float16, device_map={'': rank}, attn_implementation='sdpa', **kwargs).eval()
    processor_kwargs = kwargs.copy()
    if config['processor_max_pixels'] is not None:
        processor_kwargs['max_pixels'] = config['processor_max_pixels']
    processor = AutoProcessor.from_pretrained(source, **processor_kwargs)
    processor.tokenizer.padding_side = 'left'
    return model, processor


def run_worker(data_root, output, model_path=None, time_budget_seconds=36000, log_every=20):
    import torch
    from PIL import Image

    started = time.monotonic()
    output = Path(output)
    spec, images = load_run(output)
    rank, world = int(os.environ.get('LOCAL_RANK', '0')), int(os.environ.get('WORLD_SIZE', '1'))
    if world != spec['workers'] or not torch.cuda.is_available() or torch.cuda.device_count() < world:
        raise RuntimeError('Use torchrun --nproc_per_node=2 on GPU T4 x2.')
    done = {row['index'] for row in completed_rows(output, spec, images, repair_rank=rank)}
    pending = [row for row in images if row['index'] % world == rank and row['index'] not in done]
    if not pending:
        print(f'Rank {rank}: already complete.', flush=True)
        return
    config = spec['config']
    torch.cuda.set_device(rank)
    torch.manual_seed(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model, processor = load_backend(config, rank, model_path)
    runtime = {'rank': rank, 'world_size': world, 'python': sys.version, 'platform': platform.platform(),
               'torch': str(torch.__version__), 'cuda': torch.version.cuda,
               'gpu': torch.cuda.get_device_name(rank), 'dtype': 'float16',
               'transformers': importlib.metadata.version('transformers'),
               'accelerate': importlib.metadata.version('accelerate'),
               'processor': processor.image_processor.to_dict(),
               'max_new_tokens': config['max_new_tokens'], 'decoding': 'greedy',
               'quantization': None, 'attention': 'sdpa', 'batch_size': config['batch_size']}
    atomic_json(output / f'runtime.rank{rank}.{time.time_ns()}.json', runtime)
    path = output / f'predictions.rank{rank}.jsonl'
    processed = 0
    with path.open('a', encoding='utf-8', newline='\n') as journal:
        for start in range(0, len(pending), config['batch_size']):
            if time.monotonic() - started >= time_budget_seconds:
                print(f'Rank {rank}: time budget reached; progress saved. Resume with the same run.', flush=True)
                break
            batch = pending[start:start + config['batch_size']]
            good_rows, pil_images, errors = [], [], []
            for row in batch:
                image_path = Path(data_root) / row['relative_path']
                if file_sha256(image_path) != row['sha256']:
                    raise ValueError(f'Image bytes changed after preparation: {image_path}')
                try:
                    with Image.open(image_path) as original:
                        image = original.convert('RGB')
                        if spec['geometry'] is not None:
                            from .preprocessing import prepare_image
                            image = prepare_image(image, **spec['geometry'])
                        pil_images.append(image)
                        good_rows.append(row)
                except (OSError, ValueError) as error:
                    errors.append((row, {'type': type(error).__name__, 'message': str(error)}))
            batch_started = time.monotonic()
            try:
                outputs, token_counts = generate_batch(model, processor, pil_images, spec['prompt'],
                                                       config['max_new_tokens']) if pil_images else ([], [])
            finally:
                for image in pil_images:
                    image.close()
            elapsed = time.monotonic() - batch_started
            if len(outputs) != len(good_rows) or len(token_counts) != len(good_rows):
                raise RuntimeError('Inference returned a different number of outputs than input images.')
            results = [(row, text, tokens, None) for row, text, tokens in zip(good_rows, outputs, token_counts)]
            results.extend((row, '', 0, error) for row, error in errors)
            for row, text, tokens, error in results:
                entry = {**row, 'run_id': spec['run_id'], 'raw_output': text,
                         'output_tokens': tokens, 'error': error, 'batch_seconds': elapsed}
                journal.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
                processed += 1
            if start == 0 or processed % log_every < len(batch) or start + len(batch) == len(pending):
                print(json.dumps({'rank': rank, 'new_predictions': processed, 'pending_at_start': len(pending),
                                  'elapsed_seconds': round(time.monotonic() - started, 1)}), flush=True)


def export_report(output):
    output = Path(output)
    spec, images = load_run(output)
    rows = completed_rows(output, spec, images)
    metrics, per_class = summarize_predictions(rows, spec['labels'], len(images))
    metrics.update({'run_id': spec['run_id'], 'profile': spec['config']['profile'],
                    'prompt_mode': spec['config']['prompt_mode'], 'exact_reproduction': False,
                    'full_scope_samples': spec['full_scope_samples'],
                    'sample_limited': spec['config']['sample_limit'] is not None,
                    'processor_pixel_override': spec['config']['processor_max_pixels'],
                    'ui_retained': spec['geometry'] is None,
                    'model_id': spec['config']['model_id'], 'model_revision': spec['config']['model_revision'],
                    'prepared_manifest_sha256': spec['prepared_manifest_sha256']})
    metrics['matches_published_task_scope'] = bool(
        metrics['complete'] and not metrics['sample_limited'] and metrics['image_error_samples'] == 0
        and metrics['profile'] == 'paper_all_raw' and len(images) == 49997
        and len(spec['labels']) == 124 and metrics['processor_pixel_override'] is None)
    atomic_json(output / 'metrics.json', metrics)
    with (output / 'per_class.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)
    with (output / 'predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        fields = ['index', 'relative_path', 'label', 'raw_output', 'predictions', 'schema_valid',
                  'invalid_labels', 'error', 'correct_top1', 'correct_top5']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            parsed = parse_predictions(row['raw_output'], spec['labels'])
            predictions = parsed['predictions'] if not row.get('error') else []
            writer.writerow({**{key: row[key] for key in ['index', 'relative_path', 'label', 'raw_output']},
                             'predictions': json.dumps(predictions, ensure_ascii=False),
                             'schema_valid': parsed['schema_valid'],
                             'invalid_labels': json.dumps(parsed['invalid_labels'], ensure_ascii=False),
                             'error': json.dumps(row.get('error'), ensure_ascii=False),
                             'correct_top1': row['label'] in predictions[:1],
                             'correct_top5': row['label'] in predictions[:5]})
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'worker', 'report'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--data-root')
    parser.add_argument('--config')
    parser.add_argument('--prepared')
    parser.add_argument('--baseline-config')
    parser.add_argument('--model-path')
    parser.add_argument('--time-budget-seconds', type=int, default=36000)
    args = parser.parse_args()
    if args.stage == 'prepare':
        if not args.data_root or not args.config:
            parser.error('prepare requires --data-root and --config')
        prepare_run(args.data_root, args.output, load_config(args.config), args.prepared,
                    load_json(args.baseline_config) if args.baseline_config else None)
    elif args.stage == 'worker':
        if not args.data_root or args.time_budget_seconds < 1:
            parser.error('worker requires --data-root and a positive time budget')
        run_worker(args.data_root, args.output, args.model_path, args.time_budget_seconds)
    else:
        export_report(args.output)


if __name__ == '__main__':
    main()
