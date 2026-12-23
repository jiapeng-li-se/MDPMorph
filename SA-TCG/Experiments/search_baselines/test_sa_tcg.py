import numpy as np

from search_baselines.sa_tcg import (
    Evaluation, SAConfig, objective_weights, sa_tcg_search,
)


def test_objective_weights_shift_from_diversity_to_divergence():
    assert objective_weights(1.0, 1.0) == (0.5, 0.5)
    w1, w2 = objective_weights(0.1, 1.0)
    assert np.isclose(w1, 0.95)
    assert np.isclose(w2, 0.05)
    w1, w2 = objective_weights(1.0, 1.0, 0.25, 0.0)
    assert np.isclose(w1, 0.75)
    assert np.isclose(w2, 0.25)


def test_sa_tcg_uses_exact_budget_without_violation():
    def evaluator(candidate, reference, w1, w2):
        return Evaluation(float(candidate), float(candidate), False,
                          float(candidate), 0.0)

    def neighbor(current, progress, rng):
        return (current + 1) % 7

    result = sa_tcg_search(
        0, evaluator, neighbor,
        SAConfig(evaluation_budget=37, inner_loop=4, seed=3),
    )
    assert not result.found
    assert result.evaluations == 37
    assert len(result.history) == 37
    assert result.resource_usage["workload"]["candidate_pairs"] == 37


def test_sa_tcg_stops_at_shared_violation_event():
    calls = 0

    def evaluator(candidate, reference, w1, w2):
        nonlocal calls
        calls += 1
        return Evaluation(-float(calls), float(calls), calls == 5,
                          -float(calls), 0.0)

    result = sa_tcg_search(
        0, evaluator, lambda current, progress, rng: current + 1,
        SAConfig(evaluation_budget=20, inner_loop=3, seed=9),
    )
    assert result.found
    assert result.evaluations == 5
    assert result.first_failure_evaluation == 5
