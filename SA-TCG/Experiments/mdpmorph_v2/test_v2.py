import numpy as np
import json
import tempfile
from pathlib import Path

from mdpmorph_mrs.assumption_env import same_mode_sequence
from mdpmorph_mrs.core import ObservationStatistics
from mdpmorph_v2.common import effective_scale, identity_repeat_streams, mr5_reward_sequence
from mdpmorph_v2.fit_suite_rules import smallest_k
from mdpmorph_v2.pipeline import assert_original_gate


def test_smallest_k_controls_suite_false_positives():
    counts = np.asarray([0, 1, 1, 2, 3, 4, 4, 10] * 4)
    k, false_suites = smallest_k(counts, suite_size=100, target_fpr=0.05)
    assert k == 11
    assert false_suites == 0


def test_smallest_k_marks_impossible_rule():
    counts = np.full(32, 100)
    k, false_suites = smallest_k(counts, suite_size=100, target_fpr=0.05)
    assert k == 101
    assert false_suites == 0


def test_effective_scale_floors_constant_and_binary_dimensions():
    stats = ObservationStatistics(
        {"observation": slice(0, 3)},
        np.asarray([0.0, 0.0, 0.0]), np.asarray([0.0, 0.0, 0.0]),
        np.asarray([0.0, 0.0, 0.0]), np.asarray([0.0, 0.2, 0.0]),
        np.asarray([0.0, 1.0, 1.0]),
    )
    scale = effective_scale(stats, {
        "normalization": {
            "absolute_floor": 1e-3,
            "physical_range_floor_fraction": 0.01,
            "fixed_scale": {"2": 1.0},
        }
    })
    assert np.allclose(scale, [1e-3, 0.2, 1.0])


def test_repeatability_streams_preserve_primary_and_expand_repeatability_profile():
    assert identity_repeat_streams({}) == [0]
    assert identity_repeat_streams({"repeatability": {
        "identity_noise_mode": "independent_transition_streams",
        "identity_replicates": 3,
    }}) == [1, 2, 3]
    rewards = np.asarray([1.0, 2.0, -1.0])
    assert np.allclose(mr5_reward_sequence(rewards, {}), rewards)
    assert np.allclose(mr5_reward_sequence(rewards, {"repeatability": {
        "mr5_reward_sequence": "cumulative_prefix",
    }}), [1.0, 3.0, 2.0])


def test_terminal_class_mode_comparison_ignores_micro_contacts():
    left = [("FetchReachDense", ((1, 2),), "active"),
            ("FetchReachDense", ((2, 3),), "time_limit")]
    right = [("FetchReachDense", ((7, 8),), "active"),
             ("FetchReachDense", (), "time_limit")]
    assert not same_mode_sequence(left, right, "exact")
    assert same_mode_sequence(left, right, "terminal_class")
    changed_outcome = list(right)
    changed_outcome[-1] = ("FetchReachDense", (), "terminated")
    assert not same_mode_sequence(left, changed_outcome, "terminal_class")


def test_original_gate_ignores_inactive_rules_and_accepts_one_of_ten():
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        report = output / "original_validation/original_validation.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"summary": [
            {"relation": "MR1.1", "active": True, "killed_suites": 1, "suite_count": 10},
            {"relation": "MR2", "active": False, "killed_suites": 10, "suite_count": 10},
        ]}), encoding="utf-8")
        assert_original_gate({}, output)


def test_original_gate_override_records_failures():
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        report = output / "original_validation/original_validation.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"summary": [
            {"relation": "MR2", "active": True, "killed_suites": 2, "suite_count": 10},
        ]}), encoding="utf-8")
        assert_original_gate({}, output, allow_failed=True)
        override = json.loads(
            (output / "original_validation/gate_override.json").read_text(encoding="utf-8"))
        assert override["override_used"] is True
        assert override["failures"][0]["relation"] == "MR2"
