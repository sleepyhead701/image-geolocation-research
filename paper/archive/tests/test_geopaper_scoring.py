import math
import pytest
torch = pytest.importorskip("torch")
from geofusion.geopaper_scoring import score_trie, candidate_trie


class MutableCache:
    def __init__(self, history):
        self.history = list(history)
    def crop(self, length):
        del self.history[length:]
    def get_seq_length(self):
        return len(self.history)


def logits(history):
    # A history-sensitive toy decoder: stale cache from a sibling changes scores.
    state = sum((i+1)*v for i, v in enumerate(history))
    return torch.tensor([math.sin(state*.31 + i*.7) for i in range(11)], dtype=torch.float64)


@pytest.mark.parametrize("mutable", [False, True])
def test_shared_prefix_cache_matches_independent_teacher_forcing(mutable):
    prefix = [2, 5, 1]
    sequences = [[3, 4, 10], [3, 6, 10], [3, 4, 7, 10], [8, 10]]
    cache = MutableCache(prefix) if mutable else tuple(prefix)
    calls = []
    def advance(token, state, length):
        history = state.history if mutable else list(state)
        assert len(history) == length
        history.append(token)
        calls.append(token)
        return logits(history), state if mutable else tuple(history)
    result, info = score_trie(sequences, logits(prefix), cache, len(prefix), advance)
    expected = []
    for sequence in sequences:
        history = prefix.copy()
        score = 0.
        for token in sequence:
            score += float(logits(history).float().log_softmax(-1)[token])
            history.append(token)
        expected.append(score)
    assert result == pytest.approx(expected, abs=1e-6)
    assert info["vision_prefills"] == 1 and len(calls) < sum(len(s)-1 for s in sequences)
    if mutable:
        assert cache.history == prefix


def test_eos_probability_affects_country_ranking():
    # Candidate probability includes the stop token, not just its first token.
    vec = torch.tensor([0., 2., 1., 0.])
    def advance(token, state, length):
        return torch.tensor([0., 0., 0., -10. if token == 1 else 10.]), (token,)
    values, _ = score_trie([[1, 3], [2, 3]], vec, (), 0, advance)
    assert values[1] > values[0]


def test_duplicate_empty_and_nonfinite_candidates_fail_closed():
    with pytest.raises(ValueError):
        candidate_trie([[1], [1]])
    with pytest.raises(ValueError):
        candidate_trie([[]])
    with pytest.raises(ValueError):
        score_trie([[1]], torch.tensor([0., float("nan")]), (), 0, None)
