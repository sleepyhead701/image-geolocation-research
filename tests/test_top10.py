import torch
import pytest
from geofusion.top10 import global_order, rank_top10, fuse, lock_top5


def test_tenth_can_win_eleventh_is_excluded_and_five_are_returned():
    g = torch.arange(124, 0, -1, dtype=torch.float32)[None]
    l = torch.zeros_like(g)
    d = torch.zeros_like(g)
    l[:, 9] = 30
    d[:, 10] = 10000
    d[:, 8] = 26
    ids, values = fuse(g, l, d, 0.5, 0.5)
    assert ids.tolist() == [[9, 8, 0, 1, 2]]
    torch.testing.assert_close(values, (g + 0.5 * l + 0.5 * d).gather(1, ids))
    locked = lock_top5(g + 0.5 * l, g)
    assert set(locked.topk(5, dim=1).indices[0].tolist()) == set(range(5))


def test_tied_candidates_preserve_historical_global_order():
    scores = torch.ones(3, 124)
    order = global_order(scores)
    assert torch.equal(order[:, :5], scores.topk(5, 1).indices)
    assert torch.equal(order.sort(1).values, torch.arange(124).expand(3, -1))
    assert torch.equal(rank_top10(scores, order)[0], order[:, :5])
    with pytest.raises(ValueError):
        rank_top10(scores[:, :5], order[:, :5])
