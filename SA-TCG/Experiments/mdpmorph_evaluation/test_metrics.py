import numpy as np


def test_paper_mutation_score_definition():
    killed = np.asarray([True, False, True, True])
    assert float(np.mean(killed)) == 0.75


def test_one_violating_pair_kills_mutant_for_suite():
    violations = [0, 0, 1, 0]
    assert any(value > 0 for value in violations)

