"""Warm-start head continuation versus zero-initialized LoRA on the same images."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from geobaseline.evaluation import export_report
from geobaseline.io import file_sha256, load_json, save_csv
from geobaseline.preprocessing import mask_interface
from geobaseline.runtime import seed_everything
from geobaseline.train import save_checkpoint
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages, collate_images
from .foundation_train import classifier_loss, draw_train_indices, evaluate_head, split_tensors
from .prototype_suite import verify_cache
from .residual_cache import atomic_json
from .streetclip_extensions import SEEDS, load_probe, summarize_results
from .streetclip_views import image_canvas


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))


def attach_lora(model, config):
    model.requires_grad_(False)
    layers = model.vision_model.encoder.layers
    for layer in layers[-config['last_blocks']:]:
        for name in ('q_proj', 'v_proj'):
            base = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LoRALinear(base, config['rank'], config['alpha']))
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def adapted_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def restore_adapters(model, state):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError('LoRA parameter names changed')
    for name, value in state.items():
        parameters[name].copy_(value)


def encode_train(images, model, processor, device, size):
    fill = tuple(round(255 * value) for value in processor.image_mean)
    canvases = [image_canvas(mask_interface(im), *size, fill) for im in images]
    pixels = processor(images=canvases, return_tensors='pt', do_resize=False,
                       do_center_crop=False)['pixel_values'].to(device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        values = model(pixel_values=pixels, interpolate_pos_encoding=True).image_embeds
    return F.normalize(values.float(), dim=1)


@torch.no_grad()
def extract(model, processor, root, records, device, size):
    model.eval()
    loader = DataLoader(RawImages(root, records), batch_size=8, shuffle=False, num_workers=4,
                        collate_fn=collate_images)
    features = [encode_train(images, model, processor, device, size) for images, _ in loader]
    values = torch.cat(features)
    if len(values) != len(records) or not torch.isfinite(values).all():
        raise ValueError('Invalid adapted feature extraction')
    return values


def export(head, x, y, records, labels, support, directory, manifest, split):
    metrics, per_class, cm, predictions = evaluate_head(head, x, y, labels, support, True)
    metrics.update(manifest_sha256=manifest, split=split)
    export_report(directory, metrics, per_class, cm, predictions, records, labels, plots=False)
    return metrics


def train_method(args, method, directory, initial_head, head_spec, model_dir, data, prepared,
                 size, config, seed, run_spec, device):
    labels, _, support, dataset = prepared
    x, y, train_rows, vx, vy, val_rows, tx, ty, test_rows = data
    marker = directory / 'complete.json'
    if marker.exists():
        result = load_json(marker)
        if file_sha256(directory / 'best.pt') != result['checkpoint_sha256']:
            raise ValueError('Adaptation checkpoint changed')
        return result
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(seed, True)
    head = copy.deepcopy(initial_head).to(device)
    model = processor = None
    adapters = {}
    if method == 'lora':
        model, processor = load_encoder('streetclip', model_dir, device)
        adapters = attach_lora(model, config)
        check = extract(model, processor, args.data_root, train_rows[:16], device, size)
        cosines = (check * x[:16]).sum(1)
        if float(cosines.min()) < .995:
            raise ValueError('Online rectangular preprocessing differs from cached features')
        atomic_json(directory / 'initial_feature_check.json', {'minimum_cosine': float(cosines.min()),
                    'trainable_encoder_parameters': sum(p.numel() for p in adapters.values())})
        # Exercise the real encoder's mixed-precision backward before the full run.
        if device.type == 'cuda':
            examples = RawImages(args.data_root, train_rows[:8])
            images = [examples[i][0] for i in range(len(examples))]
            torch.cuda.reset_peak_memory_stats(device)
            smoke_loss = F.cross_entropy(head(encode_train(images, model, processor, device, size)), y[:8])
            (smoke_loss * 1024).backward()
            gradients = [p.grad for p in adapters.values() if p.grad is not None]
            if (not gradients or not all(torch.isfinite(g).all() for g in gradients)
                    or not any(bool(g.abs().sum() > 0) for g in gradients)):
                raise ValueError('LoRA mixed-precision gradient preflight failed')
            atomic_json(directory / 'gpu_preflight.json', {'loss': float(smoke_loss.detach()),
                        'micro_batch': 8, 'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 1024**3,
                        'gpu': torch.cuda.get_device_name(device), 'adapter_gradients_finite': True})
            model.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
    groups = [{'params': head.parameters(), 'lr': config['lr_head'], 'weight_decay': .0001}]
    if adapters:
        groups.append({'params': list(adapters.values()), 'lr': config['lr_lora'], 'weight_decay': 0.})
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    spec = dict(run_spec, method=method, seed=seed, initial_head=head_spec)
    last_path, best_path = directory / 'last.pt', directory / 'best.pt'

    def weights(epoch, score):
        return {'head': head.state_dict(), 'adapters': adapted_state(model) if model else {},
                'epoch': epoch, 'best_score': score, 'spec': spec}

    start, history = 1, []
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state['spec'] != spec:
            raise ValueError('Adaptation resume provenance changed')
        head.load_state_dict(state['head'])
        if model:
            restore_adapters(model, state['adapters'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start, history, best = state['epoch'] + 1, state['history'], state['best_score']
    else:
        initial_x = extract(model, processor, args.data_root, val_rows, device, size) if model else vx
        metric = evaluate_head(head, initial_x, vy, labels, support)[0]
        best = metric['macro_f1_supported']
        save_checkpoint(best_path, weights(0, best))
        atomic_json(directory / 'initial_validation.json', metric)
    counts = [int(row['train']) for row in support]
    policy = head_spec['config'].get('train_sampling', 'shuffle')
    head_config = head_spec['head']
    all_parameters = [p for group in optimizer.param_groups for p in group['params']]
    for epoch in range(start, config['epochs'] + 1):
        seed_everything(seed + epoch, True)
        order = draw_train_indices(y.cpu(), counts, policy)
        batches = [ids.tolist() for ids in order.split(8)]
        loader = (DataLoader(RawImages(args.data_root, train_rows), batch_sampler=batches,
                             num_workers=4, collate_fn=collate_images) if model else
                  ((None, ids) for ids in batches))
        head.train()
        if model:
            model.eval()  # Match the frozen preprocessing/encoder behavior; LoRA remains differentiable.
        seen, loss_sum, skipped = 0, 0., 0
        optimizer.zero_grad(set_to_none=True)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        began = time.monotonic()
        for images, indices in loader:
            ids = torch.tensor(indices, device=device)
            features = encode_train(images, model, processor, device, size) if model else x[ids]
            logits = head(features)
            loss = classifier_loss(logits, y[ids], head_config['loss'], counts, head_config['tau'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite adaptation loss')
            block_start = seen // config['effective_batch'] * config['effective_batch']
            denominator = min(config['effective_batch'], len(y) - block_start)
            scaler.scale(loss * len(indices) / denominator).backward()
            seen += len(indices)
            loss_sum += float(loss.detach()) * len(indices)
            if seen == block_start + denominator:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_parameters, 5.)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped += int(scaler.get_scale() < previous_scale)
                optimizer.zero_grad(set_to_none=True)
        if seen != len(train_rows):
            raise ValueError('Training sampling budget differs from the complete train split')
        val_features = extract(model, processor, args.data_root, val_rows, device, size) if model else vx
        metrics = evaluate_head(head, val_features, vy, labels, support)[0]
        score = metrics['macro_f1_supported']
        improved = score > best
        best = max(best, score)
        entry = {'epoch': epoch, 'train_loss': loss_sum / seen, 'val_macro_f1': score,
                 'val_top1': metrics['top1_accuracy'], 'skipped_steps': skipped,
                 'seconds': time.monotonic() - began,
                 'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == 'cuda' else 0.}
        scheduler.step()
        history.append(entry)
        if improved:
            save_checkpoint(best_path, weights(epoch, best))
        state = dict(weights(epoch, best), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), history=history)
        save_checkpoint(last_path, state)
        save_csv(directory / 'history.csv', history, list(entry))
        print(json.dumps({'stage': 'adapt_epoch', 'method': method, 'seed': seed, **entry}), flush=True)
    chosen = torch.load(best_path, map_location=device, weights_only=True)
    if chosen['spec'] != spec:
        raise ValueError('Selected adaptation checkpoint provenance changed')
    head.load_state_dict(chosen['head'])
    if model:
        restore_adapters(model, chosen['adapters'])
        vx = extract(model, processor, args.data_root, val_rows, device, size)
        tx = extract(model, processor, args.data_root, test_rows, device, size)
    export(head, vx, vy, val_rows, labels, support, directory / 'validation', dataset['manifest_sha256'], 'val')
    metrics = export(head, tx, ty, test_rows, labels, support, directory / 'test', dataset['manifest_sha256'], 'test')
    metrics.update(checkpoint_epoch=chosen['epoch'], checkpoint_sha256=file_sha256(best_path))
    atomic_json(marker, metrics)
    del model, head, optimizer, scheduler, scaler
    torch.cuda.empty_cache()
    return metrics


def paired_changes(output, support):
    counts = {row['label']: int(row['unique_images']) for row in support}
    changes = []
    for seed in SEEDS:
        predictions = {}
        for method in ('baseline', 'head_only', 'lora'):
            path = output / method / f'seed_{seed}' / 'test/predictions.csv'
            with path.open() as handle:
                predictions[method] = {r['relative_path']: r for r in csv.DictReader(handle)}
        for before, after in [('baseline', 'head_only'), ('baseline', 'lora'), ('head_only', 'lora')]:
            for name, lo, hi in [('all', 1, float('inf')), ('1-19', 1, 19), ('20-99', 20, 99)]:
                fixed = harmed = n = 0
                for path, row in predictions[before].items():
                    if lo <= counts[row['true_label']] <= hi:
                        n += 1
                        a = row['predicted_label'] == row['true_label']
                        b = predictions[after][path]['predicted_label'] == row['true_label']
                        fixed += not a and b
                        harmed += a and not b
                changes.append({'seed': seed, 'from': before, 'to': after, 'cohort': name,
                                'samples': n, 'wrong_to_correct': fixed, 'correct_to_wrong': harmed})
    save_csv(output / 'paired_changes.csv', changes, list(changes[0]))


def run_adaptation(args, prepared, selected, config, device):
    labels, rows, support, dataset = prepared
    output = args.suite / args.stage
    cache = Path(selected['cache'])
    meta = verify_cache(cache, 'streetclip', dataset['manifest_sha256'])
    model_dir = download_model('streetclip', args.models_root)
    if meta['spec']['weights'] != load_json(model_dir / 'verified_weights.json'):
        raise ValueError('Adaptation encoder differs from the frozen feature cache')
    if meta['images'] != len(rows):
        raise ValueError('Adaptation requires the complete dataset')
    size = (selected['width'], selected['height'])
    if meta['spec']['view']['canvas_width_height'] != list(size):
        raise ValueError('Adaptation resolution differs from the selected cache')
    data = tuple(value for split in ('train', 'val', 'test')
                 for value in split_tensors(cache, rows, device, split))
    results = {method: [] for method in ('baseline', 'head_only', 'lora')}
    for seed in SEEDS:
        directory = Path(selected['directory']) / f'seed_{seed}'
        head, head_spec = load_probe(directory, meta, labels, dataset['manifest_sha256'], seed, device)
        run_spec = {'manifest_sha256': dataset['manifest_sha256'], 'cache': meta['fingerprint'],
                    'initial_checkpoint_sha256': file_sha256(directory / 'best.pt'), 'config': config,
                    'size': list(size), 'source_sha256': file_sha256(Path(__file__))}
        _, _, _, _, _, _, tx, ty, test_rows = data
        baseline = export(head, tx, ty, test_rows, labels, support, output / 'baseline' / f'seed_{seed}' / 'test',
                          dataset['manifest_sha256'], 'test')
        results['baseline'].append(baseline)
        for method in ('head_only', 'lora'):
            metric = train_method(args, method, output / method / f'seed_{seed}', head, head_spec,
                                  model_dir, data, prepared, size, config, seed, run_spec, device)
            results[method].append(metric)
    summary = [summarize_results(method, metrics) for method, metrics in results.items()]
    save_csv(output / 'test_mean_std.csv', summary, list(summary[0]))
    paired_changes(output, support)
    atomic_json(output / 'complete.json', {'manifest_sha256': dataset['manifest_sha256'],
                'selected_input': selected, 'results': summary})
