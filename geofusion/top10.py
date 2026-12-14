"""Global Top-10 proposals, classwise crop evidence and uniform dense fusion."""

import math
import torch
from .streetclip_rerank import local_scores


def global_order(logits):
    """Match the experiment's original topk(5) even on a tied boundary."""
    first = logits.topk(5, dim=1).indices
    rest = logits.argsort(dim=1, descending=True, stable=True)
    taken = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, first, True)
    tail = rest[~taken.gather(1, rest)].reshape(len(logits), logits.shape[1] - 5)
    return torch.cat((first, tail), dim=1)


def lock_top5(scores, global_logits):
    """Only for the historical validation sweep of the auxiliary weight."""
    candidates = global_logits.topk(5, dim=1).indices
    floor = scores.amin(1, keepdim=True) - 10000.0
    return floor.expand_as(scores).clone().scatter_(1, candidates, scores.gather(1, candidates))


def rank_top10(scores, order):
    """Use the first ten global candidates. Ties in fused scores retain global order."""
    if scores.ndim != 2 or scores.shape != order.shape or scores.shape[1] < 10:
        raise ValueError("Expected aligned scores and global order with at least ten classes")
    pool = order[:, :10].long()
    values = scores.gather(1, pool)
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite candidate scores")
    keep = values.argsort(dim=1, descending=True, stable=True)[:, :5]
    return pool.gather(1, keep), values.gather(1, keep)


def fuse(global_logits, local_logits, dense_logits, local_weight, dense_weight):
    if global_logits.shape != local_logits.shape or global_logits.shape != dense_logits.shape:
        raise ValueError("Expected aligned global, local and dense logits")
    if not all(math.isfinite(w) and w >= 0 for w in (local_weight, dense_weight)):
        raise ValueError("Invalid fusion weight")
    scores = global_logits + local_weight * local_logits + dense_weight * dense_logits
    return rank_top10(scores, global_order(global_logits))


@torch.no_grad()
def rank_features(heads, global_features, crops, dense, local_weight, dense_weight):
    global_head, local_head, dense_head = heads
    n, dim = global_features.shape
    if crops.shape != (n, 4, dim) or dense.shape != (n, 1, dim):
        raise ValueError("Expected four crops and one uniform dense vector per image")
    return fuse(
        global_head(global_features),
        local_scores(local_head, crops, "classwise"),
        local_scores(dense_head, dense, "classwise"),
        local_weight,
        dense_weight,
    )
