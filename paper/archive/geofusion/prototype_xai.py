"""Occlusion sensitivity and train examples for the exact fused prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import ImageDraw

from geobaseline.preprocessing import FILL, mask_interface
from .foundation_backbones import encode
from .foundation_cache import RawImages
from .residual_cache import atomic_json


def tile_boxes(size, rows=4, columns=6):
    width, height = size
    return [
        (x * width // columns, y * height // rows,
         (x + 1) * width // columns, (y + 1) * height // rows)
        for y in range(rows) for x in range(columns)
    ]


def cover_tiles(image, boxes):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    for left, top, right, bottom in boxes:
        if right > left and bottom > top:
            draw.rectangle((left, top, right - 1, bottom - 1), fill=FILL)
    return result


def select_cases(targets, base, fused, support, seed, maximum=5):
    """Select reproducible examples including gains and regressions when present."""
    y, b, f = (t.detach().cpu().numpy() for t in (targets, base, fused))
    rare = np.array([int(row['unique_images']) <= 19 for row in support])[y]
    groups = {
        'fusion_corrected': (b != y) & (f == y),
        'fusion_harmed': (b == y) & (f != y),
        'rare_correct': rare & (f == y),
        'rare_error': rare & (f != y),
        'common_correct': ~rare & (f == y),
    }
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    cases, used = [], set()
    for name, mask in groups.items():
        for index in order[mask[order]]:
            if int(index) not in used:
                cases.append((name, int(index)))
                used.add(int(index))
                break
        if len(cases) == maximum:
            break
    return cases, {name: int(mask.sum()) for name, mask in groups.items()}


@torch.inference_mode()
def explain_case(*, key, model, processor, scorer, query, train_features, train_targets,
                 train_rows, test_row, cached_feature, data_root, labels, output, seed):
    """Measure fixed target-vs-runner-up margin changes after input occlusion."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = train_features.device
    image = mask_interface(query)
    boxes = tile_boxes(image.size)

    def features(images):
        return torch.cat([encode(key, images[i:i + 8], model, processor, device)
                          for i in range(0, len(images), 8)])

    original_feature = features([image])
    original = scorer(original_feature)[0]
    target, runner = original.topk(2).indices.tolist()
    cached_target = int(scorer(cached_feature.unsqueeze(0)).argmax(1).item())
    cosine = float((original_feature[0] * cached_feature).sum().item())
    if cosine < 0.995:
        raise ValueError(f'Image encoder differs from cached feature: cosine={cosine:.6f}')

    base, prototype = scorer.components(original_feature)
    base_margin = float((1 - scorer.alpha) * (base[0, target] - base[0, runner]).item())
    proto_margin = float(scorer.alpha * (prototype[0, target] - prototype[0, runner]).item())
    original_margin = float((original[target] - original[runner]).item())
    if not np.isclose(original_margin, base_margin + proto_margin, atol=1e-5):
        raise ValueError('Fusion margin decomposition failed')

    def margin_drops(masks):
        logits = scorer(features([cover_tiles(image, selected) for selected in masks]))
        return (original_margin - (logits[:, target] - logits[:, runner])).cpu().numpy()

    drops = margin_drops([[box] for box in boxes])
    influential = np.argsort(-drops, kind='stable')[:3].tolist()
    rng = np.random.default_rng(seed)
    random_tiles = [rng.choice(len(boxes), size=3, replace=False).tolist() for _ in range(8)]
    joint = margin_drops([[boxes[i] for i in ids] for ids in [influential, *random_tiles]])

    exemplars = []
    for label in (target, runner):
        eligible = torch.where(train_targets == label)[0]
        similarity = train_features[eligible] @ original_feature[0]
        best = int(similarity.argmax().item())
        row = train_rows[int(eligible[best].item())]
        reference, _ = RawImages(data_root, [row])[0]
        exemplars.append((mask_interface(reference), row, float(similarity[best].item())))

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout='constrained')
    axes = axes.ravel()
    axes[0].imshow(image)
    axes[0].set_title(f"Test image | true: {test_row['label']}")
    axes[1].imshow(image)
    bound = max(float(np.abs(drops).max()), 1e-6)
    overlay = axes[1].imshow(drops.reshape(4, 6), cmap='coolwarm', vmin=-bound, vmax=bound,
                            extent=(-.5, image.width - .5, image.height - .5, -.5),
                            interpolation='nearest', alpha=.55)
    axes[1].set_title(f'Occlusion | {labels[target]} vs {labels[runner]}')
    fig.colorbar(overlay, ax=axes[1], shrink=.8, label='Drop in logit margin')
    for ax, (reference, row, sim) in zip(axes[2:], exemplars):
        ax.imshow(reference)
        ax.set_title(f"Nearest train image | {row['label']} | cosine {sim:.3f}")
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'{key} | prototype weight {scorer.alpha:g}')
    fig.savefig(output / 'explanation.png', dpi=150)
    plt.close(fig)

    report = {
        'query': test_row['relative_path'], 'true_label': test_row['label'],
        'cached_prediction': labels[cached_target], 'explained_prediction': labels[target],
        'runner_up': labels[runner], 'cache_feature_cosine': cosine,
        'prototype_weight': scorer.alpha, 'margin': original_margin,
        'weighted_classifier_margin': base_margin, 'weighted_prototype_margin': proto_margin,
        'tiles_xyxy': boxes, 'single_tile_margin_drops': drops.tolist(),
        'top3_tiles': influential, 'top3_joint_margin_drop': float(joint[0]),
        'random_tiles': random_tiles, 'random_joint_margin_drops': joint[1:].tolist(),
        'random_mean_margin_drop': float(joint[1:].mean()),
        'nearest_train_examples': [
            {'path': row['relative_path'], 'label': row['label'], 'cosine': sim}
            for _, row, sim in exemplars
        ],
        'interpretation': 'Train neighbors illustrate similarity. Occlusion measures local '
                          'sensitivity to this mask. Cases are descriptive and selected by outcome.',
    }
    atomic_json(output / 'evidence.json', report)
    return report
