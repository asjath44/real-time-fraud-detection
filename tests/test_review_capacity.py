"""Fast, offline regression checks for fair fixed-budget ranking."""

import numpy as np
import pytest

from scripts.benchmark_review_capacity import review_at_capacity


def test_equal_budget_uses_stable_ties():
    outcome = review_at_capacity([1, 0, 1], [.8, .8, .2], 1)
    assert outcome["reviewed"] == 1
    assert outcome["fraud_detected"] == 1
    assert outcome["false_alarms"] == 0
    assert outcome["fraud_missed"] == 1


def test_capacity_caps_reviews_and_prioritizes_top_scores():
    outcome = review_at_capacity([0, 1, 1], [.3, .8, .6], 2)
    assert (outcome["reviewed"], outcome["fraud_detected"], outcome["recall"]) == (2, 2, 1)


def test_recall_is_undefined_in_window_without_positives():
    assert review_at_capacity([0, 0], [.9, .1], 1)["recall"] is None


@pytest.mark.parametrize("labels,scores,capacity", [
    ([1], [1], 0), ([1], [np.nan], 1), ([0, 1], [1], 1), ([2], [.8], 1),
])
def test_rejects_bad_input(labels, scores, capacity):
    with pytest.raises(ValueError):
        review_at_capacity(labels, scores, capacity)
