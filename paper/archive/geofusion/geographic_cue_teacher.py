"""Offline SigLIP 2 pseudo-labeling of original train images only."""
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from geobaseline.io import file_sha256, load_json, save_csv
from .durable_json import atomic_json
from .geographic_cues import (atomic_npz, label_fingerprint, probabilities_to_labels,
                             prune_unsupported, validate_bank, validate_label_arrays)


def feature_tensor(value):
    # transformers 4.57 returns tensors; newer releases return model outputs.
    if isinstance(value, torch.Tensor):
        return value
    if getattr(value, 'pooler_output', None) is not None:
        return value.pooler_output
    raise TypeError('Unexpected SigLIP 2 embedding output')


def teacher_directory(c):
    return Path(c['models_root']) / ('siglip2_' + c['teacher']['revision'][:12])


def teacher_provenance(c):
    from .foundation_backbones import MODELS
    directory = teacher_directory(c)
    verified = load_json(directory / 'verified_weights.json')
    expected = MODELS['siglip2']
    if verified['spec'] != expected or any(c['teacher'][key] != expected[key] for key in ('repo', 'revision')):
        raise ValueError('Teacher must use the pinned independent SigLIP 2 checkpoint')
    for name, digest in verified['sha256'].items():
        if file_sha256(directory / name) != digest:
            raise ValueError('Teacher weight/config bytes changed: ' + name)
    tokenizer_files = {}
    for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                 'tokenizer.model', 'spiece.model'):
        if (directory / name).is_file():
            tokenizer_files[name] = file_sha256(directory / name)
    if 'tokenizer_config.json' not in tokenizer_files or not any(
            name in tokenizer_files for name in ('tokenizer.json', 'tokenizer.model', 'spiece.model')):
        raise RuntimeError('Prepare the pinned teacher tokenizer before submitting this job')
    return {'verified_weights': verified, 'tokenizer_sha256': tokenizer_files,
            'teacher_config': c['teacher'], 'pseudo_labels_are_human_verified': False}


def prepare_labels(c, rows, bank, *, native_student, device):
    from transformers import AutoImageProcessor, AutoTokenizer, Siglip2Model
    from geobaseline.preprocessing import mask_interface
    from .foundation_cache import RawImages, collate_images
    from .streetclip_views import image_canvas
    cue_ids = validate_bank(bank)
    train = [r for r in rows if r['split'] == 'train']
    provenance = teacher_provenance(c)
    fingerprint = label_fingerprint(bank, provenance, c['manifest_sha256'], c['pseudo_labels'])
    output = Path(c['output']) / 'labels'
    output.mkdir(parents=True, exist_ok=True)
    marker, archive = output / 'complete.json', output / 'train_cues.npz'
    if marker.exists():
        prior = load_json(marker)
        if prior['fingerprint'] != fingerprint or file_sha256(archive) != prior['archive_sha256']:
            raise ValueError('Existing cue labels belong to another immutable recipe')
        return prior
    directory = teacher_directory(c)
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    processor = AutoImageProcessor.from_pretrained(str(directory), local_files_only=True, use_fast=False)
    model, loading = Siglip2Model.from_pretrained(str(directory), local_files_only=True,
        torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32, output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('Refusing partially initialized semantic teacher: ' + str(loading))
    model = model.requires_grad_(False).eval().to(device)
    student_processor = AutoImageProcessor.from_pretrained(str(native_student), local_files_only=True, use_fast=False)
    fill = tuple(round(255 * value) for value in student_processor.image_mean)
    prompts, segments = [], []
    for group in bank['groups']:
        for choice in group['choices']:
            start = len(prompts)
            prompts.extend(choice['prompts'])
            segments.append((group['id'], start, len(prompts)))
    text_features = []
    with torch.inference_mode():
        for start in range(0, len(prompts), c['teacher']['text_batch_size']):
            values = tokenizer(prompts[start:start + c['teacher']['text_batch_size']],
                padding='max_length', max_length=64, truncation=True, return_tensors='pt')
            tokens = {k: v.to(device) for k, v in values.items() if k in ('input_ids', 'attention_mask')}
            text_features.append(F.normalize(feature_tensor(model.get_text_features(**tokens)).float(), dim=1))
        text = torch.cat(text_features)
        choices = F.normalize(torch.stack([text[a:b].mean(0) for _, a, b in segments]), dim=1)
    spec = {'fingerprint': fingerprint, 'teacher': provenance, 'bank': bank,
            'manifest_sha256': c['manifest_sha256'], 'train_images': len(train),
            'teacher_input': 'UI-masked student canvas 672x294; static prompts; no country names'}
    if (output / 'spec.json').exists() and load_json(output / 'spec.json') != spec:
        raise ValueError('Teacher labeling resume recipe changed')
    atomic_json(output / 'spec.json', spec)
    probabilities_file = output / 'probabilities.npy'
    progress_file = output / 'progress.json'
    progress = load_json(progress_file) if progress_file.exists() else {'completed': 0, 'fingerprint': fingerprint}
    if progress['fingerprint'] != fingerprint or not 0 <= progress['completed'] <= len(train):
        raise ValueError('Invalid train-only labeling progress')
    if probabilities_file.exists():
        all_probabilities = np.load(probabilities_file, mmap_mode='r+')
        if all_probabilities.shape != (len(train), len(segments)):
            raise ValueError('Teacher probability cache dimensions changed')
    else:
        if progress['completed']:
            raise ValueError('Committed teacher progress has no probability cache')
        all_probabilities = np.lib.format.open_memmap(probabilities_file, mode='w+',
            dtype=np.float32, shape=(len(train), len(segments)))
    completed = int(progress['completed'])
    records = train[completed:]
    loader = DataLoader(RawImages(Path(c['data_root']), records), batch_size=c['teacher']['batch_size'],
                        shuffle=False, num_workers=2, collate_fn=collate_images)
    with torch.inference_mode():
        for images, _ in loader:
            canvases = [image_canvas(mask_interface(im), 672, 294, fill) for im in images]
            values = processor(images=canvases, return_tensors='pt', max_num_patches=c['teacher']['max_num_patches'])
            image_features = F.normalize(feature_tensor(model.get_image_features(
                **{k: v.to(device) for k, v in values.items()})).float(), dim=1)
            scores = model.logit_scale.exp().float() * (image_features @ choices.T)
            pieces, offset = [], 0
            for group in bank['groups']:
                count = len(group['choices'])
                pieces.append(scores[:, offset:offset + count].softmax(1))
                offset += count
            probabilities = torch.cat(pieces, 1).cpu().numpy()
            if not np.isfinite(probabilities).all():
                raise ValueError('Non-finite semantic teacher output')
            all_probabilities[completed:completed + len(images)] = probabilities
            all_probabilities.flush()
            completed += len(images)
            atomic_json(progress_file, {'completed': completed, 'fingerprint': fingerprint})
            if completed % 1024 < len(images) or completed == len(train):
                print(json.dumps({'stage': 'label_train_cues', 'completed': completed, 'total': len(train)}), flush=True)
    del model, tokenizer, processor, text, choices, text_features
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    grouped, offset = {}, 0
    for group in bank['groups']:
        count = len(group['choices'])
        grouped[group['id']] = np.asarray(all_probabilities[:, offset:offset + count])
        offset += count
    labels = probabilities_to_labels(grouped, bank, confidence=c['pseudo_labels']['confidence'],
                                    margin=c['pseudo_labels']['margin'])
    labels = prune_unsupported(labels, minimum_positive=c['pseudo_labels']['minimum_positive'],
                              minimum_negative=c['pseudo_labels']['minimum_negative'])
    coverage = float(labels['mask'].any(1).mean())
    report = {'fingerprint': fingerprint, 'train_images': len(train), 'cue_ids': cue_ids,
              'enabled_cues': int(labels['enabled'].sum()), 'image_coverage': coverage,
              'positive': labels['positive'].tolist(), 'negative': labels['negative'].tolist(),
              'enabled': labels['enabled'].tolist(), 'all_train_images_retained_for_country_loss': True,
              'country_labels_used_to_generate_cues': False, 'human_verified': False}
    atomic_json(output / 'quality_report.json', report)
    by_class = {}
    for i, row in enumerate(train):
        entry = by_class.setdefault(row['label_id'], {'label_id': row['label_id'],
            'label': row.get('label', row['label_id']), 'train_images': 0, 'images_with_known_cues': 0})
        entry['train_images'] += 1
        entry['images_with_known_cues'] += int(labels['mask'][i].any())
    save_csv(output / 'coverage_by_country.csv', list(by_class.values()),
             ['label_id', 'label', 'train_images', 'images_with_known_cues'])
    if report['enabled_cues'] < c['pseudo_labels']['minimum_enabled_cues'] or coverage < c['pseudo_labels']['minimum_image_coverage']:
        raise RuntimeError('Insufficient semantic label coverage/support; inspect quality_report.json, no automatic retry')
    paths = np.asarray([r['relative_path'] for r in train])
    validate_label_arrays(paths.tolist(), labels['targets'], labels['mask'], train, cue_ids)
    atomic_npz(archive, paths=paths, targets=labels['targets'], mask=labels['mask'],
               cue_ids=np.asarray(cue_ids), group_strength=labels['group_strength'])
    # One deterministic image per train class, including the rare classes.
    # This preview is generated by the approved job, not claimed to exist now.
    preview = []
    first_by_class = {}
    for i, row in enumerate(train):
        first_by_class.setdefault(row['label_id'], i)
    for i in sorted(first_by_class.values()):
        preview.append({'relative_path': train[i]['relative_path'],
                        'positive_cues': [cue_ids[j] for j in range(len(cue_ids)) if labels['mask'][i, j] and labels['targets'][i, j]],
                        'known_cues': int(labels['mask'][i].sum())})
    atomic_json(output / 'preview_train.json', preview)
    result = dict(report, archive_sha256=file_sha256(archive), scope='train_only', spec=spec)
    atomic_json(marker, result)
    return result
