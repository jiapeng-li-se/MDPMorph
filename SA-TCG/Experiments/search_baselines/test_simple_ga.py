import numpy as np

from search_baselines.simple_ga import Evaluation, GAConfig, simple_ga_search


def test_simple_ga_respects_budget_when_no_violation():
    population = np.linspace(-1.0, 1.0, 20).reshape(10, 2)
    config = GAConfig(population_size=10, elite_count=2,
                      evaluation_budget=37, seed=4)

    def evaluator(candidate, reference, progress):
        return Evaluation(float(np.sum(candidate ** 2)), 0.0, False)

    result = simple_ga_search(population, np.full(2, -1.0),
                              np.full(2, 1.0), evaluator, config)
    assert not result.found
    assert result.evaluations == 37
    assert len(result.history) == 37
    assert result.resource_usage["process_cpu_seconds"] >= 0.0
    assert result.resource_usage["peak_rss_mib"] > 0.0
    assert result.resource_usage["workload"]["candidate_pairs"] == 37
    assert result.resource_usage["normalized_resource_cost"]["effective_pairs"] == 0


def test_simple_ga_stops_on_the_shared_violation_event():
    population = np.zeros((4, 2))
    calls = 0

    def evaluator(candidate, reference, progress):
        nonlocal calls
        calls += 1
        return Evaluation(energy=-calls, mr_distance=float(calls),
                          violated=calls == 3)

    result = simple_ga_search(
        population, np.full(2, -1.0), np.full(2, 1.0), evaluator,
        GAConfig(population_size=4, elite_count=1, tournament_size=2,
                 evaluation_budget=20, seed=1),
    )
    assert result.found
    assert result.evaluations == 3
    assert result.first_failure_evaluation == 3
    assert result.resource_usage["normalized_resource_cost"]["effective_pairs"] == 1
    assert result.resource_usage["normalized_resource_cost"][
        "cpu_seconds_per_effective_pair"] >= 0.0
