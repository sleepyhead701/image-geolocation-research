"""Candidate-specific log-mean-exp pooling with a fixed global Top-5 set."""
import math
import torch
from geobaseline.evaluation import export_report
from geobaseline.metrics import summarize

WEIGHTS = (0., .125, .25, .5, .75, 1., 1.5)


def local_scores(head, crops, method):
    if method == 'mean':
        return head(crops.mean(dim=1))
    if method != 'classwise':
        raise ValueError('Unknown local pooling method: ' + method)
    n, tiles, dim = crops.shape
    logits = head(crops.reshape(n * tiles, dim)).reshape(n, tiles, -1)
    # Log-mean-exp at temperature 1 lets each country favor a different tile.
    return torch.logsumexp(logits, dim=1) - math.log(tiles)


def rerank(global_logits, local_logits, weight):
    scores, ids = global_logits.topk(5, dim=1)
    if weight:
        scores = scores + weight * local_logits.gather(1, ids)
        order = scores.argsort(dim=1, descending=True, stable=True)
        scores, ids = scores.gather(1, order), ids.gather(1, order)
    return ids, scores


def rank_report(ids, targets, labels, support):
    k = len(labels)
    cm = torch.bincount(targets * k + ids[:, 0], minlength=k * k).reshape(k, k).cpu().numpy()
    matches = ids == targets[:, None]
    c3 = torch.bincount(targets[matches[:, :3].any(1)], minlength=k).cpu().numpy()
    c5 = torch.bincount(targets[matches.any(1)], minlength=k).cpu().numpy()
    metrics, per_class = summarize(cm, c3, c5, 0., labels, support)
    metrics.pop('unweighted_nll')
    return metrics, per_class, cm


@torch.no_grad()
def select_weight(base, local, targets, labels, support):
    grid = []
    for weight in WEIGHTS:
        ids, _ = rerank(base, local, weight)
        metrics, *_ = rank_report(ids, targets, labels, support)
        grid.append((metrics['macro_f1_supported'], metrics['top1_accuracy'], -weight))
    return max(grid)


@torch.no_grad()
def evaluate(directory, ids, scores, targets, records, labels, support, manifest, seed):
    metrics, per_class, cm = rank_report(ids, targets, labels, support)
    metrics.update({'manifest_sha256': manifest, 'seed': seed, 'split': 'test',
                    'prediction_score_type': 'softmax conditional on the fixed global Top-5'})
    probabilities = scores.softmax(dim=1).tolist()
    predictions = [{'index': i, 'top_ids': top, 'top_scores': probs}
                   for i, (top, probs) in enumerate(zip(ids.tolist(), probabilities))]
    export_report(directory, metrics, per_class, cm, predictions, records, labels, plots=False)
    return metrics
