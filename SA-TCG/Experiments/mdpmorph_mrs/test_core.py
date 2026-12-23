import numpy as np

from mdpmorph_mrs.core import Rollout, action_distance, mr2_reward_difference, sequence_rmse, tail_distance_curve


def test_action_distance():
    assert action_distance(1, 1, True) == 0
    assert action_distance(1, 0, True) == 1
    assert np.isclose(action_distance([0, 0], [3, 4], False), 5)


def test_sequence_distances():
    assert sequence_rmse(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])) == 0
    ks, values = tail_distance_curve(np.array([[0.0], [1.0]]), np.array([[0.0], [2.0]]))
    assert ks.tolist() == [0, 1]
    assert np.all(values >= 0)


def test_mr2_indices():
    source = Rollout([], [], np.array([1.0, 2.0, 3.0, 4.0]), False, False)
    follow = Rollout([], [], np.array([1.0, 2.0, 3.0, 4.0]), False, False)
    value, i, j = mr2_reward_difference(source, follow, 1.0, 0.5)
    assert i > j
    assert (i, j) == (3, 0)
    assert np.isclose(value, -9.0)


def test_mr2_matches_exhaustive_existential_statistic():
    source = Rollout([], [], np.array([2.0, -5.0, 4.0, 8.0]), False, False)
    follow = Rollout([], [], np.array([3.0, -7.0, 9.0]), False, False)
    value, i, j = mr2_reward_difference(source, follow)
    source_sum = np.cumsum(source.rewards)
    follow_sum = np.cumsum(follow.rewards)
    candidates = [(follow_sum[jj] - source_sum[ii], ii, jj)
                  for ii in range(1, len(source_sum))
                  for jj in range(min(ii, len(follow_sum)))]
    expected = min(candidates)
    assert np.isclose(value, expected[0])
    assert (i, j) == expected[1:]
