import numpy as np

from mdpmorph_thresholds.fit import adaptive_candidates, select_candidate


def test_adaptive_candidates_preserve_original_satisfaction():
    original = np.array([0.0, 0.012, 0.029, 0.011])
    candidates, trace = adaptive_candidates(original, 0.01, 0.1, 100, 3)
    assert trace
    assert candidates
    assert all(np.all(original < threshold) for threshold in candidates)


def test_selection_uses_tightest_zero_false_positive_threshold():
    original = np.array([0.0, 0.1])
    threshold = select_candidate([0.3, 0.2, 0.11], original)
    assert threshold == 0.11
