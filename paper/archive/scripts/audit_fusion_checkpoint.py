"""Read-only validation diagnostics for a completed fusion checkpoint.

No training or checkpoint selection. Missing/permuted branches at inference are
perturbation diagnostics, not substitutes for independently trained ablations.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from geobaseline.io import load_prepared
from geobaseline.metrics import summarize
from geobaseline.runtime import seed_worker, seed_everything
from geofusion.cache import load_cache_metadata
from geofusion.data import FusionDataset
from geofusion.model import GeoFusion


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def metric_report(logits, targets, labels, support):
    top = logits.argsort(1)[:, -5:][:, ::-1]
    cm = np.zeros((len(labels), len(labels)), np.int64)
    np.add.at(cm, (targets, top[:, 0]), 1)
    correct = {}
    for k in [3, 5]:
        correct[k] = np.bincount(targets, weights=(targets[:, None] == top[:, :k]).any(1), minlength=len(labels))
    nll = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(targets), reduction='sum').item()
    metrics, per_class = summarize(cm, correct[3], correct[5], nll, labels, support)
    return metrics, per_class, top[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=str(ROOT/'compressed_dataset'))
    parser.add_argument('--checkpoint', default=str(ROOT/'output/results/job_10312/HPC/runs/fusion_v1/best.pt'))
    parser.add_argument('--features', default=str(ROOT/'output/results/job_10312/HPC/data/fusion_features_v1/features.npz'))
    parser.add_argument('--prepared', default=str(ROOT/'artifacts/baseline124'))
    parser.add_argument('--output', default=str(ROOT/'output/analysis/fusion_job10312_audit'))
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(406)
    torch.set_num_threads(2)
    labels, rows, support, summary = load_prepared(args.prepared)
    provenance = load_cache_metadata(args.features, summary)
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert checkpoint['labels'] == labels and checkpoint['manifest_sha256'] == summary['manifest_sha256']
    for name, expected in checkpoint['implementation_sha256'].items():
        actual = hashlib.sha256((ROOT/'geofusion'/name).read_bytes()).hexdigest()
        assert actual == expected, f'Source differs from the trained run: {name}'
    assert checkpoint['cache_fingerprint'] == provenance['fingerprint']
    validation = [r for r in rows if r['split'] == 'val']
    assert len(validation) == 7497
    config = checkpoint['config']
    data = FusionDataset(args.data_root, validation, args.features, config, training=False)
    device = torch.device(args.device)
    model = GeoFusion(len(labels), pretrained=False, use_signs=True, use_road=True)
    model.load_state_dict(checkpoint['model'])
    model.eval().to(device)
    del checkpoint
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == 'cuda', worker_init_fn=seed_worker)
    captured = []
    def before_head(module, inputs):
        captured.append(inputs[0].detach().float().cpu().numpy())
    hook = model.head.register_forward_pre_hook(before_head)
    scores, targets, indices = [], [], []
    started = time.monotonic()
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            *inputs, target, index = batch
            # Verify the local validation images belong to the frozen split.
            for i in index.tolist():
                path = Path(args.data_root)/validation[i]['relative_path']
                assert hashlib.sha256(path.read_bytes()).hexdigest() == validation[i]['sha256']
            inputs = [x.to(device, non_blocking=True) for x in inputs]
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                logits = model(*inputs)
            scores.append(logits.float().cpu().numpy())
            targets.append(target.numpy())
            indices.append(index.numpy())
            if step == 0 or (step+1) % 50 == 0:
                print(json.dumps({'done':sum(len(x) for x in targets), 'total':len(data),
                                  'elapsed_seconds':round(time.monotonic()-started, 1)}), flush=True)
    hook.remove()
    x, logits, targets, indices = map(np.concatenate, [captured, scores, targets, indices])
    assert np.array_equal(indices, np.arange(len(validation)))
    assert x.shape == (len(validation), 1924)
    # Score every perturbation through the same trained head in FP32. The full
    # FP32-head control quantifies any difference from original AMP execution.
    head = model.head.cpu().float().eval()
    def score(vectors):
        with torch.inference_mode():
            return head(torch.from_numpy(vectors)).numpy()
    no_sign = x.copy(); no_sign[:, 1280:1859] = 0
    no_road = x.copy(); no_road[:, 1859:] = 0
    no_both = no_sign.copy(); no_both[:, 1859:] = 0
    rng = np.random.default_rng(406)
    sign_present = x[:, 1856] > 0
    road_present = x[:, -1] > 0
    perm_sign = x.copy()
    selected = np.flatnonzero(sign_present)
    perm_sign[selected, 1280:1859] = x[rng.permutation(selected), 1280:1859]
    perm_road = x.copy()
    selected = np.flatnonzero(road_present)
    perm_road[selected, 1859:] = x[rng.permutation(selected), 1859:]
    variants = {'full_original_amp':logits, 'full_fp32_head_control':score(x),
                'sign_zeroed':score(no_sign), 'road_zeroed':score(no_road),
                'both_zeroed':score(no_both), 'sign_permuted_among_present':score(perm_sign),
                'road_permuted_among_present':score(perm_road)}
    reports, class_rows, predictions = {}, [], {}
    for name, values in variants.items():
        metrics, per_class, predicted = metric_report(values, targets, labels, support)
        reports[name] = metrics
        predictions[name] = predicted
        for row in per_class:
            class_rows.append({'variant':name, **row})
    control = reports['full_fp32_head_control']
    for name, metrics in reports.items():
        metrics['top1_delta_pp_vs_control'] = 100*(metrics['top1_accuracy']-control['top1_accuracy'])
        metrics['macro_f1_delta_vs_control'] = metrics['macro_f1_supported']-control['macro_f1_supported']
        masks = {'sign_present':sign_present, 'sign_absent':~sign_present,
                 'road_present':road_present, 'road_absent':~road_present}
        metrics['subset_top1'] = {key:{'samples':int(mask.sum()),
            'top1_accuracy':float((predictions[name][mask]==targets[mask]).mean())}
            for key,mask in masks.items()}
    history = json.loads((checkpoint_path.parent/'history.json').read_text())
    expected = next(h for h in history if h['epoch'] == 9)
    full = reports['full_original_amp']
    # Kernels differ between H200/T4 and the local GPU; tolerate one sample of
    # numerical disagreement but report exact values rather than replacing them.
    assert abs(full['top1_accuracy']-expected['val_top1']) <= 1/len(validation)
    rng = np.random.default_rng(406)
    difference = (predictions['full_fp32_head_control']==targets).astype(np.int8)
    paired = {}
    for name in variants:
        d = (predictions[name]==targets).astype(np.int8)-difference
        bootstrap = np.array([d[rng.integers(0,len(d),len(d))].mean()*100 for _ in range(1000)])
        paired[name] = {'lost_correct':int((d==-1).sum()), 'gained_correct':int((d==1).sum()),
                        'top1_delta_pp':float(d.mean()*100),
                        'paired_bootstrap_95_percentile_interval_pp':np.quantile(bootstrap,[.025,.975]).tolist()}
    # Metadata-only coverage and crop size statistics use train/val, never new
    # test predictions or tuned thresholds.
    coverage = []
    for label in labels:
        for split in ['train','val']:
            rr = [r for r in rows if r['label']==label and r['split']==split]
            ids = [data.paths[r['relative_path']] for r in rr]
            flags = (data.scores[ids]>0).any(1) if ids else np.array([],bool)
            coverage.append({'label':label,'split':split,'images':len(rr),
                             'with_sign':int(flags.sum()),'sign_fraction':float(flags.mean()) if len(flags) else None})
    crop_lengths=[]
    for row in rows:
        if row['split'] not in ['train','val']:
            continue
        i=data.paths[row['relative_path']]
        for box,confidence in zip(data.boxes[i], data.scores[i]):
            if confidence>0:
                crop_lengths.append(min((box[2]-box[0])*int(row['width']), (box[3]-box[1])*int(row['height'])))
    report={'description':'Inference-time perturbations on held-out validation, no retraining or checkpoint selection.',
            'limitations':['Zeroing/permutation creates distribution shifts and does not identify trained-ablation gains.',
                           'Bootstrap intervals condition on this fixed checkpoint; they omit training-seed and geographic-group uncertainty.',
                           'Validation has already been used to select this checkpoint; this audit is exploratory.'],
            'split':'val','samples':len(validation),'checkpoint_epoch':9,
            'source_and_image_sha256_verified':True,'config':config,
            'elapsed_seconds':time.monotonic()-started,
            'local_device':torch.cuda.get_device_name(device) if device.type=='cuda' else str(device),
            'amp_control_max_abs_logit_difference':float(np.max(np.abs(variants['full_original_amp']-variants['full_fp32_head_control']))),
            'sign_crop_min_side_pixels_quantiles':dict(zip(['min','q25','median','q75','max'],map(float,np.quantile(crop_lengths,[0,.25,.5,.75,1])))),
            'variants':reports,'paired_comparisons':paired}
    save_json(output/'validation_diagnostics.json',report)
    for filename,records in [('coverage_by_label.csv',coverage),('per_class_by_variant.csv',class_rows)]:
        with (output/filename).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    result_rows=[{'variant':name, **{key:metrics[key] for key in ['samples','top1_accuracy','top3_accuracy','top5_accuracy',
                 'macro_f1_supported','weighted_f1','unweighted_nll','top1_delta_pp_vs_control','macro_f1_delta_vs_control']}}
                 for name,metrics in reports.items()]
    with (output/'validation_variants.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(result_rows[0])); writer.writeheader(); writer.writerows(result_rows)
    np.savez_compressed(output/'validation_diagnostic_predictions.npz', targets=targets,
                        paths=np.asarray([r['relative_path'] for r in validation]), **predictions)
    print(json.dumps({'saved':str(output),'metrics':result_rows,'paired':paired},indent=2),flush=True)


if __name__ == '__main__':
    main()
