"""Exact token-trie likelihood ranking, with a single image prefill.

Scores are unnormalised SUM log p(label tokens, end-of-turn | image, prompt).
They are not generated Top-5 guesses and do not alter the original-answer run.
Only text KV branches are evaluated after prefill; each mutable cache is cropped
back to its parent before visiting a sibling. Tuple caches are immutable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass
class Node:
    children: dict = field(default_factory=dict)
    terminals: list = field(default_factory=list)


def candidate_trie(sequences):
    root = Node()
    seen = set()
    for index, seq in enumerate(sequences):
        seq = tuple(seq)
        if not seq or seq in seen or any(not isinstance(t, int) or t < 0 for t in seq):
            raise ValueError("Candidate token sequences must be distinct and nonempty")
        seen.add(seq)
        node = root
        for token in seq:
            node = node.children.setdefault(token, Node())
        node.terminals.append(index)
    return root


def score_trie(sequences, logits, cache, prefix_length, advance):
    """advance(token, cache, total_parent_length) -> (next_logits, new_cache).

    The callback owns model-specific attention/position logic. Returned logits
    must be one complete vocabulary vector. Tests compare against teacher forcing.
    """
    import torch
    tree = candidate_trie(sequences)
    scores = [None] * len(sequences)
    visits = 0

    def walk(node, vector, state, depth, total):
        nonlocal visits
        values = torch.log_softmax(vector.float(), dim=-1)
        for token, child in node.children.items():
            if token >= values.numel():
                raise ValueError("Candidate token outside the model vocabulary")
            score = total + float(values[token].item())
            if not math.isfinite(score):
                raise ValueError("Nonfinite token log probability")
            for index in child.terminals:
                scores[index] = score
            if child.children:
                next_logits, next_state = advance(token, state, prefix_length + depth)
                visits += 1
                walk(child, next_logits, next_state, depth + 1, score)
                if hasattr(state, "crop"):
                    state.crop(prefix_length + depth)
                    if state.get_seq_length() != prefix_length + depth:
                        raise ValueError("Mutable KV cache did not restore its parent")

    walk(tree, logits.reshape(-1), cache, 0, 0.)
    if any(s is None for s in scores):
        raise ValueError("An unscored candidate must not enter the result table")
    return scores, {"text_forward_calls": visits, "candidate_count": len(scores),
                    "score": "sum_logprob_including_end_of_turn", "vision_prefills": 1}
