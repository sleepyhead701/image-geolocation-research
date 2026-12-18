"""Symmetric, candidate-conditioned region reliability; no labels in inference."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('E6_pair_crop', 'E7_global_context', 'E8_candidate_embedding', 'E9_full')


class PairwiseCropWeighter(nn.Module):
    def __init__(self, arm, class_embeddings, dimension=768, projection=16, hidden=48, scale=25.):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown learned local-evidence ablation')
        embeddings = torch.as_tensor(class_embeddings, dtype=torch.float32).detach().clone()
        if embeddings.ndim != 2 or embeddings.shape[1] != dimension:
            raise ValueError('Candidate embeddings must be frozen classifier rows')
        self.arm, self.scale = arm, scale
        self.has_global = arm in ('E7_global_context', 'E9_full')
        self.has_candidates = arm in ('E8_candidate_embedding', 'E9_full')
        self.register_buffer('class_embeddings', F.normalize(embeddings, dim=-1))
        self.crop_project = nn.Linear(dimension, projection)
        size = projection + 2
        if self.has_global:
            self.global_project = nn.Linear(dimension, projection)
            size += projection + 3
        if self.has_candidates:
            self.candidate_project = nn.Linear(dimension, projection, bias=False)
            size += 2 * projection
        self.weight_net = nn.Sequential(nn.Linear(size, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        # A uniform, numerically stable starting point. This is never called trained epoch 0.
        nn.init.zeros_(self.weight_net[-1].weight)
        nn.init.zeros_(self.weight_net[-1].bias)

    def forward(self, crops, global_features, logits, global_logits, candidates, details=False, uniform=False):
        n, regions, k = logits.shape
        if k < 2 or crops.shape[:2] != (n, regions) or candidates.shape != (n, k):
            raise ValueError('Mismatched regions or candidate set')
        a, b = torch.triu_indices(k, k, 1, device=logits.device)
        delta = logits[:, :, a] - logits[:, :, b]
        crop = torch.tanh(self.crop_project(F.normalize(crops, dim=-1)))
        pieces = [crop[:, :, None, :].expand(-1, -1, len(a), -1),
                  (delta.abs() / self.scale).unsqueeze(-1),
                  ((logits[:, :, a] + logits[:, :, b]) / (2 * self.scale)).unsqueeze(-1)]
        if self.has_global:
            g = torch.tanh(self.global_project(F.normalize(global_features, dim=-1)))
            difference = (global_logits[:, a] - global_logits[:, b]).abs() / self.scale
            mean = (global_logits[:, a] + global_logits[:, b]) / (2 * self.scale)
            alignment = F.cosine_similarity(crops, global_features[:, None, :], dim=-1)
            pieces.extend([g[:, None, None, :].expand(-1, regions, len(a), -1),
                           difference[:, None, :, None].expand(-1, regions, -1, -1),
                           mean[:, None, :, None].expand(-1, regions, -1, -1),
                           alignment[:, :, None, None].expand(-1, -1, len(a), -1)])
        if self.has_candidates:
            e = self.candidate_project(self.class_embeddings[candidates])
            # Symmetric inputs: swapping A/B changes neither the sum nor absolute difference.
            pair = torch.cat((e[:, a] + e[:, b], (e[:, a] - e[:, b]).abs()), dim=-1)
            pieces.append(pair[:, None, :, :].expand(-1, regions, -1, -1))
        weight_logits = self.weight_net(torch.cat(pieces, dim=-1)).squeeze(-1)
        weights = torch.full_like(delta, 1 / regions) if uniform else weight_logits.softmax(dim=1)
        margins = (weights * delta).sum(dim=1)
        evidence = torch.zeros((n, k), dtype=logits.dtype, device=logits.device)
        evidence = evidence.index_add(1, a, margins).index_add(1, b, -margins) / (k - 1)
        if details:
            return evidence, {'pairs': torch.stack((a, b), 1), 'weights': weights,
                              'delta': delta, 'margins': margins}
        return evidence


def covered_candidate_loss(scores, candidates, labels, train_counts, tau=.5):
    """Labels supervise loss only; never insert the true class into candidates."""
    match = candidates == labels[:, None]
    covered = match.any(1)
    if not covered.any():
        return scores.sum() * 0, 0
    prior = torch.as_tensor(train_counts, device=scores.device, dtype=scores.dtype).clamp_min(1)
    prior = (prior / prior.sum()).log()
    adjusted = scores[covered] + tau * prior[candidates[covered]]
    target = match[covered].to(torch.int64).argmax(1)
    return F.cross_entropy(adjusted, target), int(covered.sum())


def fuse_learned(data, evidence, gamma, beta, retain_lme=False):
    """Same coefficient scale as E3/E4; a zero trained-component weight is a fallback."""
    scores = np.asarray(data['baseline'], dtype=np.float64).copy()
    scores += (beta - data['base_beta']) * data['dense']
    if not retain_lme:
        scores -= data['base_lambda'] * data['old_lme']
    return scores + .9 * gamma * evidence


def selective_mask(data, policy, threshold=0.):
    n = len(data['baseline'])
    if policy == 'never':
        return np.zeros(n, dtype=bool)
    if policy == 'all':
        return np.ones(n, dtype=bool)
    ranked = np.sort(data['baseline'], axis=1)
    uncertain = ranked[:, -1] - ranked[:, -2] <= threshold
    if policy == 'gap':
        return uncertain
    if policy == 'gap_or_disagreement':
        branches = [data['global'].argmax(1), data['old_lme'].argmax(1)]
        if data['base_beta']:
            branches.append(data['dense'].argmax(1))
        disagree = np.any(np.stack(branches, 1) != branches[0][:, None], axis=1)
        return uncertain | disagree
    raise ValueError('Unknown selective-reranking rule')


def choose_fusion(data, evidence, counts, grid, metric_fn, top_fn):
    history, best, selected = [], None, None
    for retain in (False, True):
        for gamma in grid:
            for beta in grid if data['base_beta'] else [0.]:
                scores = fuse_learned(data, evidence, gamma, beta, retain)
                m = metric_fn(top_fn(scores, data['candidates'])[0], data['y'], counts)
                row = dict(gamma=gamma, raw_alpha=.9 * gamma, beta=beta, retain_lme=retain,
                           val_macro_f1=m['macro_f1_supported'], val_top1=m['top1_accuracy'])
                history.append(row)
                rank = (row['val_macro_f1'], row['val_top1'], -abs(beta-data['base_beta']),
                        -gamma, int(retain))
                if best is None or rank > best:
                    best, selected = rank, row
    return dict(selected), history


def choose_selective(data, proposed, counts, thresholds, metric_fn, top_fn):
    best, selected, history = None, None, []
    rules = [('never', 0.), ('all', 0.)]
    rules += [(p, t) for p in ('gap', 'gap_or_disagreement') for t in thresholds]
    for policy, threshold in rules:
        mask = selective_mask(data, policy, threshold)
        scores = np.where(mask[:, None], proposed, data['baseline'])
        m = metric_fn(top_fn(scores, data['candidates'])[0], data['y'], counts)
        row = dict(policy=policy, threshold=threshold, fraction_reranked=float(mask.mean()),
                   val_macro_f1=m['macro_f1_supported'], val_top1=m['top1_accuracy'])
        history.append(row)
        rank = (row['val_macro_f1'], row['val_top1'], -row['fraction_reranked'])
        if best is None or rank > best:
            best, selected = rank, row
    return selected, history
