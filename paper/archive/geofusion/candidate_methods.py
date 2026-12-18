"""Candidate-conditional losses and global-prefix candidate selection."""
import torch
from torch.nn import functional as F

from .streetclip_rerank import rank_report

THRESHOLDS = (0., .25, .5, 1., 2., 4.)
FIXED = {'B0_top5': 5, 'B1_top10': 10, 'B2_top20': 20, 'B3_all124': 124}


def ranking_loss(scores, targets, candidates, kind, margin=1., hard_negatives=2):
    """Unadjusted scores; never insert the ground truth into the candidate set."""
    matches = candidates == targets[:, None]
    eligible = matches.any(1)
    if not bool(eligible.any()):
        return scores.sum()*0., eligible
    chosen = scores.gather(1, candidates)[eligible]
    positions = matches[eligible].long().argmax(1)
    if kind == 'listwise':
        return F.cross_entropy(chosen, positions), eligible
    if kind != 'pairwise': raise ValueError('Unknown ranking loss')
    positive = chosen.gather(1, positions[:, None])
    negatives = chosen.masked_fill(matches[eligible], -torch.inf)
    hardest = negatives.topk(min(hard_negatives, candidates.shape[1]-1), dim=1).values
    return F.relu(margin+hardest-positive).mean(), eligible


def global_order(logits):
    """Retain exactly the existing topk(5) pool, with a deterministic remaining tail."""
    first = logits.topk(5, dim=1).indices
    rest = logits.argsort(dim=1, descending=True, stable=True)
    taken = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, first, True)
    tail = rest[~taken.gather(1, rest)].reshape(len(logits), logits.shape[1]-5)
    return torch.cat((first, tail), dim=1)


def adaptive_sizes(gap, disagreement, threshold):
    low = gap < threshold
    sizes = torch.full_like(disagreement, 5, dtype=torch.long)
    sizes[low | (disagreement > 0)] = 10
    sizes[(low & (disagreement > 0)) | (disagreement == 2)] = 20
    sizes[low & (disagreement == 2)] = 124
    return sizes


def rank_candidates(scores, order, sizes):
    if scores.shape != order.shape or scores.shape[1] != 124:
        raise ValueError('Expected aligned 124-country scores/order')
    if not bool(((sizes >= 5) & (sizes <= 124)).all()):
        raise ValueError('Candidate pool must contain at least five countries')
    mask = torch.arange(124, device=scores.device)[None] < sizes[:, None]
    values = scores.gather(1, order).masked_fill(~mask, -torch.inf)
    # Stable ties preserve the original global order, including its Top-5.
    selected = values.argsort(dim=1, descending=True, stable=True)[:, :5]
    return order.gather(1, selected), values.gather(1, selected)


def policy_sizes(table, policy, threshold=None):
    if policy in FIXED:
        return torch.full((len(table['scores']),), FIXED[policy], dtype=torch.long,
                          device=table['scores'].device)
    if policy != 'B4_adaptive' or threshold not in THRESHOLDS:
        raise ValueError('Unknown adaptive policy')
    first = table['order'][:, 0]
    disagreement = (table['branches'] != first[:, None]).long().sum(1)
    return adaptive_sizes(table['gap'], disagreement, threshold)


def select_policies(tables, targets, labels, support):
    """One threshold and one overall policy across all three validation seeds."""
    if set(tables) != {406, 407, 408} or set(targets) != set(tables):
        raise ValueError('Require all three validation seeds')
    rows = []
    for policy, threshold in [(p, None) for p in FIXED] + [('B4_adaptive', t) for t in THRESHOLDS]:
        metrics = []; costs = []
        for seed, table in tables.items():
            sizes = policy_sizes(table, policy, threshold)
            ids, _ = rank_candidates(table['scores'], table['order'], sizes)
            metrics.append(rank_report(ids, targets[seed], labels, support)[0])
            costs.append(float(sizes.float().mean()))
        rows.append({'policy': policy, 'threshold': threshold,
                     'val_macro_f1_mean': sum(m['macro_f1_supported'] for m in metrics)/3,
                     'val_top1_mean': sum(m['top1_accuracy'] for m in metrics)/3,
                     'mean_candidate_count': sum(costs)/3})
    def key(row):
        return (row['val_macro_f1_mean'], row['val_top1_mean'], -row['mean_candidate_count'],
                -list(FIXED).index(row['policy']) if row['policy'] in FIXED else -4,
                -(row['threshold'] or 0))
    adaptive = max((r for r in rows if r['policy'] == 'B4_adaptive'), key=key)
    candidates = [r for r in rows if r['policy'] in FIXED]+[adaptive]
    return {'adaptive_threshold': adaptive['threshold'], 'chosen_policy': max(candidates, key=key)['policy'],
            'validation_candidates': rows, 'test_used_for_selection': False,
            'adaptive_is_heuristic': True, 'conformal_coverage_guarantee': False}


def coverage_metrics(table, ids, targets, sizes, support):
    hit = table['order'] == targets[:, None]
    rank = hit.long().argmax(1)+1
    original = rank <= 5
    covered = rank <= sizes
    correct = ids[:, 0] == targets
    base_ids,_ = rank_candidates(table['scores'],table['order'],torch.full_like(sizes,5))
    base_correct = base_ids[:,0] == targets
    counts = torch.tensor([int(r['unique_images']) for r in support], device=targets.device)[targets]
    groups = {}
    for name, low, high in [('all',1,float('inf')),('1-19',1,19),('20-99',20,99),('100-499',100,499),('500+',500,float('inf'))]:
        mask = (counts >= low) & (counts <= high); n = int(mask.sum())
        groups[name] = {'samples': n, 'candidate_coverage': float(covered[mask].float().mean()) if n else 0.,
                        'global_top5_coverage': float(original[mask].float().mean()) if n else 0.,
                        'mean_k': float(sizes[mask].float().mean()) if n else 0.,
                        'correct_top1_outside_global_top5': int((mask & correct & ~original).sum()),
                        'correct_to_wrong_vs_B0': int((mask & base_correct & ~correct).sum()),
                        'wrong_to_correct_vs_B0': int((mask & ~base_correct & correct).sum())}
    return {'cohorts': groups, 'mean_k': float(sizes.float().mean()), 'max_k': int(sizes.max()),
            'pool_misses': int((~covered).sum()), 'final_predictions_per_image': 5}
