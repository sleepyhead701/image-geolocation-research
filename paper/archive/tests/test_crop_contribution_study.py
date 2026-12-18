from itertools import combinations

import numpy as np
import pytest

from geofusion.crop_contribution_study import paired_counts, removal_analysis, softmax
from geofusion.discriminative_local import lme


def test_paired_counts_distinguish_fixes_and_regressions():
    before = np.array([False, True, False, True, True])
    after = np.array([True, True, True, False, True])
    result = paired_counts(before, after)
    assert (result['wrong_to_correct'], result['correct_to_wrong'], result['net_correct']) == (2, 1, 1)
    assert result['after_accuracy'] - result['before_accuracy'] == pytest.approx(.2)
    assert paired_counts(np.zeros(8,dtype=bool),np.ones(8,dtype=bool))['mcnemar_exact_two_sided_p'] == 1/128


def test_deletion_uses_only_model_weights_and_renormalizes_and_uniform_averages_outcomes():
    raw = np.array([[[6., -1.], [0., 3.], [0., 0.], [-1., 0.]]])
    base = np.array([[0., 1.]])
    candidates = np.array([[7, 8]])
    before, full, deleted, info = removal_analysis(base, raw, candidates, np.array([7]), .5)
    assert before['prediction'].item() == 8 and full['prediction'].item() == 7
    for k in (1, 2):
        comparison, details = deleted[k]
        assert comparison['high_pooling_weight']['removed'][0,0] == 0
        expected = []
        for removed, actual in zip(combinations(range(4), k), details):
            keep = [i for i in range(4) if i not in removed]
            probability = softmax(base + .5*lme(raw[:,keep]), 1)[0,0]
            assert actual['winner_prob'].item() == pytest.approx(probability)
            expected.append(probability)
        assert comparison['uniform_all_subsets']['winner_prob'].item() == pytest.approx(np.mean(expected))
    assert not deleted[1][0]['high_pooling_weight']['correct'].item()
    assert deleted[1][0]['low_pooling_weight']['correct'].item()
    _, _, alternate, _ = removal_analysis(base, raw, candidates, np.array([8]), .5)
    np.testing.assert_array_equal(alternate[2][0]['high_pooling_weight']['removed'],deleted[2][0]['high_pooling_weight']['removed'])
    assert info['winner_pooling_mass'].sum() == pytest.approx(1)


def test_uncovered_true_country_is_not_added_or_assigned_a_margin():
    before, after, _, info = removal_analysis(np.ones((1, 2)),np.zeros((1, 4, 2)),np.array([[0, 1]]),np.array([2]),.5)
    assert not info['covered'].item() and not after['correct'].item()
    assert np.isnan(after['true_margin']).all() and np.isnan(before['true_prob']).all()
