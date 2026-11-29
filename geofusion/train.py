"""Fresh three-stage reproduction of the user-selected GeoGuessr method.

Never initializes from a GeoGuessr-trained checkpoint. Reuses only immutable
per-image embeddings of the official frozen backbone for the warm-up head.
All selections are sealed on validation before test scoring; deterministic\nper-image features can be cached beforehand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, load_prepared
from geobaseline.runtime import seed_everything
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages
from .foundation_train import CountryHead, train_head
from .global_train import train_global
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora, encode_train, restore_adapters
from .streetclip_lora_rerank import (build_cache, cache_fingerprint, fit_reranker,
                                    split_cache)
from .streetclip_rerank import evaluate, local_scores, rerank

MANIFEST = 'ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
COUNTS = {'train': 34997, 'val': 7495, 'test': 7504}
HEAD = {'name': 'cosine_la_tau05', 'kind': 'cosine', 'loss': 'logit_adjusted', 'tau': .5}
WARMUP = {'epochs': 100, 'patience': 101, 'batch_size': 512, 'image_batch_size': 16,
          'num_workers': 4, 'lr_linear': .003, 'lr_cosine': .001,
          'weight_decay': .0001, 'cosine_scale': 25., 'deterministic': True,
          'train_sampling': 'shuffle'}
LORA = {'rank': 8, 'alpha': 16, 'last_blocks': 2}
TRAIN = {'epochs': 6, 'patience': 7, 'micro_batch': 8, 'effective_batch': 32,
         'workers': 4, 'lr_head': 1e-4, 'lr_lora': 1e-4, 'tau': .5,
         'checkpoint_steps': 100}


def verify_split(prepared):
    labels, rows, support, summary = load_prepared(prepared)
    if (len(labels) != 124 or len(rows) != 49996 or summary['split_counts'] != COUNTS
            or summary['manifest_sha256'] != MANIFEST):
        raise ValueError('The full immutable visual-grouped GeoGuessr split is required')
    if len({r['relative_path'] for r in rows}) != len(rows):
        raise ValueError('Repeated image in split manifest')
    return labels, rows, support, summary


def verify_frozen_cache(cache, rows, weights):
    meta = load_json(cache/'complete.json')
    spec = meta['spec']
    if (spec['manifest_sha256'] != MANIFEST or spec['weights'] != weights
            or spec.get('view',{}).get('canvas_width_height') != [672,294]
            or load_json(cache/'paths.json') != [r['relative_path'] for r in rows]):
        raise ValueError('Warm-up cache differs from dataset or official backbone')
    # Hash every committed array, rather than accepting a success marker alone.
    checks = meta.get('sha256', {})
    for name, checksum in checks.items():
        if file_sha256(cache/name) != checksum:
            raise ValueError('Frozen cache checksum mismatch: '+name)
    values = np.load(cache/'features.npy', mmap_mode='r')
    if values.shape != (len(rows), 768) or not np.isfinite(values).all():
        raise ValueError('Invalid frozen feature cache')
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prepared', 'models-root', 'frozen-cache', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--seed', type=int, choices=(406,407,408), required=True)
    p.add_argument('--data-root', type=Path)
    a = p.parse_args()
    a.root = a.root.resolve()
    a.data_root = (a.data_root or a.root/'data/compressed_dataset').resolve()
    for path in (a.prepared,a.models_root,a.frozen_cache,a.output,a.data_root):
        if not path.resolve().is_relative_to(a.root):
            raise ValueError('Path leaves authorized working directory')
    if not torch.cuda.is_available():
        raise RuntimeError('Run on a Slurm-allocated MIG GPU')
    torch.set_num_threads(2)
    device = torch.device('cuda')
    labels, rows, support, summary = verify_split(a.prepared)
    native = download_model('streetclip', a.models_root)
    weights = load_json(native/'verified_weights.json')
    cache_meta = verify_frozen_cache(a.frozen_cache, rows, weights)
    plan = {'manifest_sha256': MANIFEST, 'split_counts': COUNTS, 'seed': a.seed,
            'warmup': WARMUP, 'head': HEAD, 'lora': LORA, 'global_training': TRAIN,
            'native_weights': weights, 'source_sha256': file_sha256(__file__),
            'initialization': 'Official StreetCLIP only; newly trained warm-up head',
            'selection': 'Validation Macro-F1 only; fixed historical hyperparameters',
            'test_access': 'Only after global checkpoint, local checkpoint and lambda are sealed'}
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/'plan.json').exists() and load_json(a.output/'plan.json') != plan:
        raise ValueError('Resume configuration changed')
    atomic_json(a.output/'plan.json',plan)
    if (a.output/'complete.json').exists():
        print(json.dumps(load_json(a.output/'complete.json')),flush=True)
        return
    warm = a.output/'warmup'
    train_head(encoder='streetclip',head=HEAD,seed=a.seed,config=WARMUP,
               cache=a.frozen_cache,cache_meta=cache_meta,labels=labels,rows=rows,
               support=support,summary=summary,output=warm,device=device)
    initial = torch.load(warm/'best.pt',map_location='cpu',weights_only=True)
    head = CountryHead(initial['dimension'],len(labels)).to(device)
    head.load_state_dict(initial['model'])
    # Head construction consumes RNG; reset immediately before encoder/LoRA
    # initialization, matching the original experiment's initialization order.
    seed_everything(a.seed,True)
    model, processor = load_encoder('streetclip',native,device)
    adapters = attach_lora(model,LORA)
    sample_rows = [r for r in rows if r['split']=='train'][:8]
    images = [RawImages(a.data_root,sample_rows)[i][0]
              for i in range(len(sample_rows))]
    features = encode_train(images,model,processor,device,(672,294))
    mapping = {r['relative_path']:i for i,r in enumerate(rows)}
    frozen = np.load(a.frozen_cache/'features.npy',mmap_mode='r')
    expected = torch.as_tensor(frozen[[mapping[r['relative_path']] for r in sample_rows]].copy(),device=device)
    if float((features*expected).sum(1).min()) < .995:
        raise ValueError('Online preprocessing differs from frozen rectangular cache')
    target = torch.tensor([int(r['label_id']) for r in sample_rows],device=device)
    (torch.nn.functional.cross_entropy(head(features),target)*1024).backward()
    grads = [v.grad for v in adapters.values() if v.grad is not None]
    if not grads or not all(torch.isfinite(v).all() for v in grads) or not any(v.abs().sum()>0 for v in grads):
        raise ValueError('Real GPU LoRA gradient preflight failed')
    model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True)
    atomic_json(a.output/'gpu_preflight.json',{'gpu':torch.cuda.get_device_name(),
        'trainable_lora_parameters':sum(v.numel() for v in adapters.values()),
        'finite_nonzero_gradients':True,'native_cache_match':True})
    global_dir = a.output/'global'
    selected = train_global(global_dir,a.seed,model,head,processor,
        a.data_root,rows,labels,support,device,
        {'manifest_sha256':MANIFEST,'lora':LORA,'labels':labels,
         'warmup_sha256':file_sha256(warm/'best.pt'),'native_weights':weights},TRAIN)
    state = torch.load(global_dir/'best.pt',map_location=device,weights_only=True)
    head.load_state_dict(state['head']);restore_adapters(model,state['adapters'])
    model.eval().requires_grad_(False);head.eval().requires_grad_(False)
    cache = a.output/'features'
    spec = cache_fingerprint(rows,MANIFEST,selected['checkpoint_sha256'],weights,a.seed)
    meta = build_cache(cache,rows,a.data_root,model,processor,device,spec)
    del model,processor,features,expected,state
    torch.cuda.empty_cache()
    gx,cx,y,_ = split_cache(cache,rows,device,'train')
    vx,vc,vy,_ = split_cache(cache,rows,device,'val')
    with torch.no_grad():
        base,vbase = head(gx),head(vx)
    local_dir = a.output/'local'
    selection = fit_reranker(local_dir,a.seed,(cx,y,base),(vc,vy,vbase),
        labels,support,device,{'manifest_sha256':MANIFEST,
        'global_checkpoint_sha256':selected['checkpoint_sha256'],'cache':meta['fingerprint']})
    sealed = {'seed':a.seed,'global':selected,'local':selection,'manifest_sha256':MANIFEST}
    atomic_json(a.output/'selection_sealed_before_test.json',sealed)
    del gx,cx,y,vx,vc,vy,base,vbase
    gx,cx,y,records = split_cache(cache,rows,device,'test')
    local = CountryHead(meta['dimension'],len(labels)).to(device)
    chosen = torch.load(local_dir/'best.pt',map_location=device,weights_only=True)
    local.load_state_dict(chosen['model']);local.eval()
    with torch.no_grad():
        base = head(gx)
        ids,scores = rerank(base,local_scores(local,cx,'classwise'),selection['weight'])
    if not torch.equal(ids.sort(1).values,base.topk(5,1).indices.sort(1).values):
        raise ValueError('Reranker changed the global candidate set')
    metrics = evaluate(a.output/'test',ids,scores,y,records,labels,support,MANIFEST,a.seed)
    metrics.update(method='StreetCLIP LoRA672 cosine LA candidate rerank',
        retrained=True,selection_sha256=file_sha256(a.output/'selection_sealed_before_test.json'))
    atomic_json(a.output/'test/metrics.json',metrics)
    # Portable adapter bundle: official backbone is referenced by immutable hash.
    from geobaseline.train import save_checkpoint
    save_checkpoint(a.output/'inference.pt',{'head':head.state_dict(),
        'adapters':torch.load(global_dir/'best.pt',map_location='cpu',weights_only=True)['adapters'],
        'local_head':local.state_dict(),'labels':labels,'lambda':selection['weight'],
        'lora':LORA,'size':[672,294],'crop_size':336,'native_weights':weights,
        'manifest_sha256':MANIFEST,'seed':a.seed})
    atomic_json(a.output/'complete.json',{'plan':plan,'selection':sealed,'metrics':metrics,
        'inference_sha256':file_sha256(a.output/'inference.pt')})
    print(json.dumps({'stage':'complete','seed':a.seed,'metrics':metrics}),flush=True)


if __name__=='__main__':
    main()
