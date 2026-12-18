"""Grad-CAM on the exact 672x294 LoRA classifier, paired with occlusion.

Reference: Selvaraju et al., ICCV 2017; ViT target-layer adaptation following
https://jacobgil.github.io/pytorch-gradcam-book/vision_transformers.html.
The class-logit map is standard Grad-CAM. The contrastive map differentiates
the fixed top-1 minus runner-up logit to match the occlusion objective.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
import textwrap

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from geobaseline.io import file_sha256, load_json, load_prepared, read_csv, save_csv
from geobaseline.preprocessing import mask_interface
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages
from .foundation_train import CountryHead
from .prototype_xai import cover_tiles
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora, encode_train, restore_adapters
from .streetclip_lora_xai import relocate, validate_prediction
from .streetclip_views import image_canvas


def spatial_gradcam(activation, gradient, height, width):
    """Exclude CLS, average patch gradients per channel, sum and apply ReLU."""
    expected = height * width + 1
    if (activation.ndim != 3 or activation.shape != gradient.shape
            or activation.shape[0] != 1 or activation.shape[1] != expected):
        raise ValueError(f'Expected one CLS plus {height}x{width} rectangular patches')
    a, g = activation[:, 1:].float(), gradient[:, 1:].float()
    if not torch.isfinite(a).all() or not torch.isfinite(g).all() or float(g.abs().sum()) == 0:
        raise ValueError('Invalid or zero patch gradients; check the ViT target layer')
    alpha = g.mean(dim=1, keepdim=True)
    signed = (alpha * a).sum(dim=-1).reshape(height, width)
    positive = signed.clamp_min(0)
    maximum = float(positive.max())
    normalized = positive / maximum if maximum > 0 else torch.zeros_like(positive)
    return normalized.detach().cpu().numpy(), signed.detach().cpu().numpy(), {
        'patch_gradient_l1': float(g.abs().sum()), 'raw_positive_max': maximum,
        'zero_positive_map': maximum == 0,
    }


def compute_gradcams(model, head, pixels):
    """Input gradients enable attribution even when all model weights are frozen."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError('Grad-CAM cannot execute inside torch.inference_mode')
    height, width = pixels.shape[-2:]
    patch = model.config.patch_size
    if height % patch or width % patch:
        raise ValueError('Input dimensions must be multiples of the patch size')
    layer = model.vision_model.encoder.layers[-1].layer_norm1
    captured = []
    hook = layer.register_forward_hook(lambda module, inputs, output: captured.append(output))
    try:
        with torch.enable_grad():
            pixels = pixels.detach().clone().requires_grad_(True)
            with torch.autocast(pixels.device.type, dtype=torch.float16, enabled=pixels.is_cuda):
                embeddings = model(pixel_values=pixels, interpolate_pos_encoding=True).image_embeds
            logits = head(F.normalize(embeddings.float(), dim=1))[0]
            if len(captured) != 1 or not torch.isfinite(logits).all():
                raise ValueError('Unexpected target-layer execution or invalid logits')
            target, runner = logits.topk(2).indices.tolist()
            maps = {}
            for index, (name, score) in enumerate([
                ('class_logit', logits[target]), ('contrastive_margin', logits[target]-logits[runner])
            ]):
                gradient = torch.autograd.grad(score, captured[0], retain_graph=index == 0)[0]
                cam, signed, diagnostic = spatial_gradcam(captured[0].detach(), gradient.detach(),
                                                         height // patch, width // patch)
                maps[name] = {'positive': cam, 'signed': signed, 'diagnostic': diagnostic}
            return logits.detach(), maps
    finally:
        hook.remove()


def content_bounds(original_size, canvas_size):
    width, height = original_size
    cw, ch = canvas_size
    ratio = min(cw / width, ch / height)
    rw, rh = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (cw-rw)//2, (ch-rh)//2
    return left, top, left+rw, top+rh


def project_cam(cam, original_size, canvas_size):
    """Upsample to the canvas then undo its exact letterbox, never stretch it."""
    canvas = Image.fromarray(cam.astype('float32')).resize(canvas_size, Image.Resampling.BILINEAR)
    bounds = content_bounds(original_size, canvas_size)
    return np.asarray(canvas.crop(bounds).resize(original_size, Image.Resampling.BILINEAR)).copy()


def pixel_inputs(image, processor, device, size):
    fill = tuple(round(255 * value) for value in processor.image_mean)
    canvas = image_canvas(mask_interface(image), *size, fill)
    return processor(images=[canvas], return_tensors='pt', do_resize=False,
                     do_center_crop=False)['pixel_values'].to(device)


def explain(row, metadata, evidence, model, processor, head, labels, root, device, size, output, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    query, _ = RawImages(root/'data/compressed_dataset', [row])[0]
    image = mask_interface(query)
    pixels = pixel_inputs(image, processor, device, size)
    logits, cams = compute_gradcams(model, head, pixels)
    # Confirm the attributed graph preserves the original inference pipeline.
    with torch.inference_mode():
        reference = head(encode_train([image], model, processor, device, size))[0]
    difference = float((logits-reference).abs().max())
    if difference > .03 or int(logits.argmax()) != int(reference.argmax()):
        raise ValueError('Attribution forward differs from the unchanged inference model')
    target, runner = logits.topk(2).indices.tolist()
    if (labels[target] != evidence['lora']['predicted_label']
            or labels[runner] != evidence['lora']['runner_up']):
        raise ValueError('Grad-CAM and occlusion have different original targets')
    maps = {name: project_cam(values['positive'], image.size, size) for name, values in cams.items()}
    boxes = evidence['tiles_xyxy']
    tile_scores = [float(maps['contrastive_margin'][y0:y1, x0:x1].mean())
                   for x0, y0, x1, y1 in boxes]
    top3 = np.argsort(-np.asarray(tile_scores), kind='stable')[:3].tolist()
    with torch.inference_mode():
        hidden = cover_tiles(image, [boxes[i] for i in top3])
        changed = head(encode_train([hidden], model, processor, device, size))[0]
    original_margin = float(reference[target]-reference[runner])
    cam_drop = original_margin-float(changed[target]-changed[runner])

    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout='constrained')
    axes[0, 0].imshow(image)
    axes[0, 0].set_title(textwrap.fill(f"True: {row['label']} | prediction: {labels[target]}", 58))
    for ax, name, title in [
        (axes[0, 1], 'class_logit', f"Grad-CAM | class logit: {labels[target]}"),
        (axes[1, 0], 'contrastive_margin', f"Grad-CAM | {labels[target]} minus {labels[runner]}")
    ]:
        ax.imshow(image)
        heat = ax.imshow(maps[name], cmap='inferno', vmin=0, vmax=1, alpha=.55)
        ax.set_title(textwrap.fill(title, 58))
        fig.colorbar(heat, ax=ax, shrink=.72, label='Positive CAM normalized per map')
    ax = axes[1, 1]
    ax.imshow(image)
    drops = np.asarray(evidence['lora']['single_tile_margin_drops']).reshape(4, 6)
    bound = max(float(np.abs(drops).max()), 1e-6)
    heat = ax.imshow(drops, cmap='coolwarm', vmin=-bound, vmax=bound, alpha=.55,
                     extent=(-.5, image.width-.5, image.height-.5, -.5), interpolation='nearest')
    ax.set_title(textwrap.fill(f"Occlusion | {labels[target]} minus {labels[runner]}", 58))
    fig.colorbar(heat, ax=ax, shrink=.72, label='Drop in fixed logit margin')
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle(f"StreetCLIP LoRA 672 x 294 | seed {seed} | {metadata['group']}")
    fig.savefig(output/'gradcam_vs_occlusion.png', dpi=150)
    plt.close(fig)
    np.savez_compressed(output/'raw_cam.npz',
                        class_logit_positive=cams['class_logit']['positive'],
                        class_logit_signed=cams['class_logit']['signed'],
                        contrastive_positive=cams['contrastive_margin']['positive'],
                        contrastive_signed=cams['contrastive_margin']['signed'])
    result = {'query': row['relative_path'], 'true_label': row['label'], **metadata,
              'prediction': labels[target], 'runner_up': labels[runner],
              'target_layer': 'vision_model.encoder.layers[-1].layer_norm1',
              'patch_grid_height_width': list(cams['class_logit']['positive'].shape),
              'canvas_width_height': list(size), 'unletterbox_xyxy': content_bounds(image.size, size),
              'gradient_checks': {name: value['diagnostic'] for name, value in cams.items()},
              'attribution_vs_inference_max_logit_difference': difference,
              'gradcam_margin_top3_tiles': top3, 'gradcam_margin_top3_joint_drop': cam_drop,
              'occlusion_top3_joint_drop': evidence['lora']['top3_joint_margin_drop'],
              'random_mean_joint_drop': evidence['lora']['random_mean_margin_drop'],
              'interpretation': 'Class-logit Grad-CAM is standard positive gradient-weighted activation. '
              'The contrastive variant targets top1 minus runnerup to match occlusion. '
              'Each CAM is independently normalized from zero to one. Occlusion is signed and uses logit units. '
              'Do not compare colors numerically between the methods. These are descriptive local attributions, '
              'not semantic segmentation or proof of causal reliance. Top3 checks use the existing illustrative subset.'}
    atomic_json(output/'evidence.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prepared', 'suite', 'models-root', 'occlusion', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    for path in (args.prepared, args.suite, args.models_root, args.occlusion, args.output):
        relocate(path, args.root)
    if not torch.cuda.is_available():
        raise RuntimeError('Use a Slurm GPU allocation')
    torch.set_num_threads(4)
    device = torch.device('cuda')
    occlusion = load_json(args.occlusion/'complete.json')
    selection = load_json(args.occlusion/'case_selection.json')['cases']
    labels, rows, support, dataset = load_prepared(args.prepared)
    if (len(labels) != 124 or dataset['split_counts']['test'] != 7504
            or occlusion['manifest_sha256'] != dataset['manifest_sha256']):
        raise ValueError('Expected the same complete visual-grouped test split as occlusion')
    seed = occlusion['selected_seed']
    candidates = []
    for candidate in (406, 407, 408):
        metric = load_json(args.suite/f'lora/seed_{candidate}/validation/metrics.json')
        candidates.append((metric['macro_f1_supported'], metric['top1_accuracy'], -candidate))
    if seed != -max(candidates)[2]:
        raise ValueError('Checkpoint seed was not selected on validation')
    checkpoint_dir = args.suite/f'lora/seed_{seed}'
    checkpoint = checkpoint_dir/'best.pt'
    checksum = file_sha256(checkpoint)
    if checksum != occlusion['checkpoint_sha256'] or checksum != load_json(checkpoint_dir/'complete.json')['checkpoint_sha256']:
        raise ValueError('Grad-CAM and occlusion must use identical LoRA weights')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    spec, size = state['spec'], tuple(occlusion['canvas_width_height'])
    from . import streetclip_adapt
    if (spec['source_sha256'] != file_sha256(Path(streetclip_adapt.__file__))
            or spec['manifest_sha256'] != dataset['manifest_sha256'] or size != (672, 294)
            or spec['method'] != 'lora' or spec['seed'] != seed or spec['size'] != list(size)
            or spec['initial_head']['labels'] != labels):
        raise ValueError('Checkpoint source, preprocessing or labels differ from the trained model')
    initial = spec['initial_head']
    dimension = state['head']['linear.weight'].shape[1]
    head = CountryHead(dimension, len(labels), initial['head']['kind'], initial['config']['cosine_scale'])
    head.load_state_dict(state['head']); head.to(device).eval().requires_grad_(False)
    model_dir = download_model('streetclip', args.models_root)
    selected = load_json(args.suite/'selected_input.json')
    cache_meta = load_json(relocate(selected['cache'], args.root)/'complete.json')
    if (load_json(model_dir/'verified_weights.json') != cache_meta['spec']['weights']
            or spec['cache'] != cache_meta['fingerprint']):
        raise ValueError('Pretrained encoder weights differ from LoRA initialization')
    model, processor = load_encoder('streetclip', model_dir, device)
    attach_lora(model, spec['config']); restore_adapters(model, state['adapters'])
    model.eval().requires_grad_(False)
    before = {key: value.detach().cpu().clone() for key, value in model.named_parameters() if 'lora_' in key}
    predictions = {r['relative_path']: r for r in read_csv(checkpoint_dir/'test/predictions.csv')}
    records = {r['relative_path']: r for r in rows if r['split'] == 'test'}
    args.output.mkdir(parents=True, exist_ok=True)
    plan = {'checkpoint_sha256': checksum, 'seed': seed, 'checkpoint_epoch': state['epoch'],
            'manifest_sha256': dataset['manifest_sha256'], 'canvas_width_height': list(size),
            'patch_grid_height_width': [21, 48], 'source_sha256': file_sha256(Path(__file__)),
            'occlusion_complete_sha256': file_sha256(args.occlusion/'complete.json'),
            'selection_sha256': file_sha256(args.occlusion/'case_selection.json'),
            'target_layer': 'vision_model.encoder.layers[-1].layer_norm1',
            'methods': ['Grad-CAM class logit', 'Grad-CAM contrastive margin', 'paired occlusion margin'],
            'references': ['https://arxiv.org/abs/1610.02391',
                           'https://jacobgil.github.io/pytorch-gradcam-book/vision_transformers.html']}
    if (args.output/'run.json').exists() and load_json(args.output/'run.json') != plan:
        raise ValueError('Export plan changed; use a new output directory')
    atomic_json(args.output/'run.json', plan)
    reports = []
    for i, case in enumerate(selection, 1):
        row = records[case['path']]
        evidence_path = args.occlusion/f'{i:02d}_{case["group"]}'/'evidence.json'
        evidence = load_json(evidence_path)
        if evidence['query'] != row['relative_path'] or evidence['checkpoint_seed'] != seed:
            raise ValueError('Occlusion case differs from the selected test image')
        directory = args.output/f'{i:02d}_{case["group"]}'
        report = explain(row, case, evidence, model, processor, head, labels, args.root, device, size,
                         directory, seed)
        # Validate probabilities from the differentiable pass against the saved test evaluation.
        query, _ = RawImages(args.root/'data/compressed_dataset', [row])[0]
        with torch.inference_mode():
            logits = head(encode_train([query], model, processor, device, size))[0]
        validate_prediction(logits, predictions[row['relative_path']], labels)
        reports.append(report)
        print(json.dumps({'case': i, 'total': len(selection), 'true': row['label'],
                          'prediction': report['prediction'], 'grid': report['patch_grid_height_width']}), flush=True)
    for key, value in model.named_parameters():
        if key in before and not torch.equal(value.detach().cpu(), before[key]):
            raise ValueError('Attribution unexpectedly modified the adapter weights')
    summary = [{'case': i, 'group': r['group'], 'selection': r['selection'], 'query': r['query'],
                'true_label': r['true_label'], 'prediction': r['prediction'],
                'gradcam_margin_top3_joint_drop': r['gradcam_margin_top3_joint_drop'],
                'occlusion_top3_joint_drop': r['occlusion_top3_joint_drop'],
                'random_mean_joint_drop': r['random_mean_joint_drop']}
               for i, r in enumerate(reports, 1)]
    save_csv(args.output/'summary.csv', summary, list(summary[0]))
    subset = [r for r in reports if r['selection'] == 'stratified_before_predictions']
    complete = {**plan, 'cases': len(reports), 'stratified_cases': len(subset),
                'checkpoint_unchanged': True, 'prediction_reproduction_passed': True,
                'descriptive_stratified_mean_gradcam_top3_drop': mean(r['gradcam_margin_top3_joint_drop'] for r in subset),
                'descriptive_stratified_mean_random_top3_drop': mean(r['random_mean_joint_drop'] for r in subset),
                'limitations': 'Small descriptive subset; independently normalized positive CAMs. '
                'The contrastive variant matches occlusion targets; the class-logit map has a different objective. '
                'No claim of independent faithfulness validation or semantic object localization.'}
    atomic_json(args.output/'complete.json', complete)
    print(json.dumps(complete), flush=True)


if __name__ == '__main__':
    main()
