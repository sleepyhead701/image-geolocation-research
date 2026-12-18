"""Context-conditioned crop gates and exactly parameter-matched MLP controls."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from geobaseline.io import file_sha256, load_json, save_csv
from geobaseline.runtime import seed_everything
from geobaseline.train import save_checkpoint
from .foundation_train import CountryHead, classifier_loss
from .residual_cache import atomic_json
from .streetclip_lora_rerank import CONFIG
from .streetclip_rerank import WEIGHTS, rank_report, rerank


FUSION = dict(CONFIG, hidden=32)


class CropFusion(nn.Module):
    def __init__(self, dimension, classes, candidate_embeddings, mode, hidden=32):
        super().__init__()
        if mode not in ('crop_gate', 'crop_gate_mlp_control', 'candidate_gate', 'candidate_gate_mlp_control'):
            raise ValueError('Unknown crop fusion mode')
        self.mode = mode
        self.local = CountryHead(dimension, classes)
        self.global_proj = nn.Linear(dimension, hidden, bias=False)
        self.crop_proj = nn.Linear(dimension, hidden, bias=False)
        if mode.startswith('candidate'):
            self.candidate_proj = nn.Linear(dimension, hidden, bias=False)
        self.out = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.out.weight)
        self.register_buffer('candidates', F.normalize(candidate_embeddings.detach().clone(), dim=-1))

    def forward(self, global_features, crops, return_weights=False):
        batch, tiles, dim = crops.shape
        logits = self.local(crops.reshape(batch*tiles, dim)).reshape(batch, tiles, -1)
        query = self.global_proj(global_features)
        conditional = self.mode.startswith('candidate')
        control = self.mode.endswith('mlp_control')
        projection = self.candidate_proj if conditional else self.crop_proj
        if control:
            # The same parameter budget predicts class-score corrections from
            # pooled crops; it cannot select individual crop positions.
            hidden = query[:, None] + self.crop_proj(crops.mean(1))[:, None] + projection(self.candidates)[None]
            delta = self.out(torch.tanh(hidden)).squeeze(-1)
            result = torch.logsumexp(logits, 1)-math.log(tiles)+delta
            weights = None
        elif conditional:
            hidden = query[:, None, None] + self.crop_proj(crops)[:, :, None] + self.candidate_proj(self.candidates)[None, None]
            weights = self.out(torch.tanh(hidden)).squeeze(-1).softmax(1)
            result = (weights*logits).sum(1)
        else:
            hidden = query[:, None] + self.crop_proj(crops)
            weights = self.out(torch.tanh(hidden)).squeeze(-1).softmax(1)
            result = (weights[:, :, None]*logits).sum(1)
        return (result, weights) if return_weights else result


@torch.no_grad()
def score_features(model, global_features, crops, batch_size=512):
    return torch.cat([model(global_features[i:i+batch_size], crops[i:i+batch_size])
                      for i in range(0, len(crops), batch_size)])


@torch.no_grad()
def choose_weight(global_logits, local, targets, labels, support):
    candidates = []
    for weight in WEIGHTS:
        metric = rank_report(rerank(global_logits, local, weight)[0], targets, labels, support)[0]
        candidates.append((metric['macro_f1_supported'], metric['top1_accuracy'], -weight))
    return max(candidates)


def fit_fusion(directory, seed, mode, train, validation, embeddings, labels, support, device,
               provenance, config=None):
    config = dict(FUSION if config is None else config)
    spec = {'seed': seed, 'mode': mode, 'config': config, 'provenance': provenance,
            'weights': list(WEIGHTS), 'selection': 'validation Macro-F1, Top-1, lower weight, earlier epoch'}
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json') != spec:
        raise ValueError('Fusion resume plan changed')
    atomic_json(directory/'spec.json', spec)
    if (directory/'training_complete.json').exists():
        complete = load_json(directory/'training_complete.json')
        if complete['spec'] != spec or file_sha256(directory/'best.pt') != complete['checkpoint_sha256']:
            raise ValueError('Fusion checkpoint changed')
        return complete
    gx, crops, targets, base = train
    vx, vcrops, vy, vbase = validation
    seed_everything(seed, True)
    model = CropFusion(crops.shape[-1], len(labels), embeddings, mode, config['hidden']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config['epochs'], eta_min=config['eta_min'])
    count = torch.tensor([int(r['train']) for r in support], device=device)
    best_path, last_path = directory/'best.pt', directory/'last.pt'
    if last_path.exists():
        last = torch.load(last_path, map_location=device, weights_only=True)
        if last['spec'] != spec:
            raise ValueError('Fusion checkpoint plan changed')
        model.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        scheduler.load_state_dict(last['scheduler'])
        start, history, best, selected = last['epoch']+1, last['history'], tuple(last['best']), last['selection']
    else:
        metric = rank_report(vbase.topk(5, 1).indices, vy, labels, support)[0]
        selected = {'epoch': 0, 'weight': 0., 'val_macro_f1': metric['macro_f1_supported'], 'val_top1': metric['top1_accuracy']}
        best = (selected['val_macro_f1'], selected['val_top1'], 0., 0)
        history, start = [selected], 1
        save_checkpoint(best_path, {'model': model.state_dict(), 'spec': spec, 'selection': selected})
    for epoch in range(start, config['epochs']+1):
        seed_everything(seed+epoch, True)
        model.train()
        for ids in torch.randperm(len(targets), device=device).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            combined = base[ids]+config['train_weight']*model(gx[ids], crops[ids])
            loss = classifier_loss(combined, targets[ids], 'logit_adjusted', count, config['tau'])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite fusion loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        scheduler.step()
        model.eval()
        rank = choose_weight(vbase, score_features(model, vx, vcrops, config['batch_size']), vy, labels, support)
        entry = {'epoch': epoch, 'weight': -rank[2], 'val_macro_f1': rank[0], 'val_top1': rank[1]}
        history.append(entry)
        if (*rank, -epoch) > best:
            best, selected = (*rank, -epoch), entry
            save_checkpoint(best_path, {'model': model.state_dict(), 'spec': spec, 'selection': selected})
        save_checkpoint(last_path, {'model': model.state_dict(), 'spec': spec, 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'epoch': epoch, 'history': history, 'best': best, 'selection': selected})
        save_csv(directory/'validation_history.csv', history, list(history[0]))
        if epoch == 1 or epoch % 10 == 0:
            print({'stage': mode, 'seed': seed, **entry}, flush=True)
    complete = {'spec': spec, **selected, 'checkpoint_sha256': file_sha256(best_path),
                'trainable_parameters': sum(p.numel() for p in model.parameters())}
    atomic_json(directory/'training_complete.json', complete)
    return complete
