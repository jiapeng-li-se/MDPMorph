"""Single-candidate MR evaluator shared by search baselines.

The implementation mirrors ``mdpmorph_v2.suite_runner`` so random search,
SimpleGA, and SA-TCG can use the same transformations, distances, policy
loading, thresholds, and state normalization.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from mdpmorph_mrs.adapters import adapter_for
from mdpmorph_mrs.assumption_env import (
    same_mode_sequence,
    set_transition_noise_stream,
)
from mdpmorph_mrs.core import (
    TRANSFORM_BY_RELATION,
    action_distance,
    mr2_reward_difference,
    normalized_state_sequence,
    sequence_rmse,
    tail_distance_curve,
)
from mdpmorph_mrs.runner import (
    CaseArchive,
    load_policy,
    load_statistics,
    make_environment,
    policy_action,
    read_json,
    restore_case,
    rollout,
)
from mdpmorph_v2.common import (
    effective_scale,
    identity_repeat_streams,
    mr5_reward_sequence,
)


@dataclass(frozen=True)
class CandidateResult:
    relation: str
    raw_score: float | None
    threshold: float
    violated: bool
    applicable: bool
    source_length: int | None
    followup_length: int | None
    metadata: dict[str, Any]


class MRCandidateEvaluator:
    """Evaluate one archived source state for one MR and one policy."""

    def __init__(self, config_path: Path, rules_path: Path, model_path: Path,
                 policy_kind: str = "auto",
                 source_cases_path: Path | None = None):
        self.config_path = config_path.resolve()
        self.config = read_json(self.config_path)
        self.rules_path = rules_path.resolve()
        rules_payload = read_json(self.rules_path)
        self.rules = rules_payload["rules"]
        self.env_root = self.config_path.parents[1]
        configured_archive = (
            self.config_path.parent / self.config["source_cases"]).resolve()
        self.archive_path = (source_cases_path.resolve()
                             if source_cases_path is not None else configured_archive)
        self.archive = CaseArchive(self.archive_path)
        # Thresholds and normalized MR distances were fitted with the selected
        # v2 archive statistics. Keep those statistics when searching a larger
        # candidate pool so the score definition remains unchanged.
        self.statistics = load_statistics(configured_archive.parent / "manifest.json")
        self.state_scale = effective_scale(self.statistics, self.config)
        self.adapter = adapter_for(self.config["name"])
        probe = make_environment(self.config)
        try:
            self.policy, self.policy_metadata = load_policy(
                str(model_path.resolve()), policy_kind, self.config,
                self.env_root, probe)
            self.maximum_steps = int(
                self.config.get("maximum_steps") or probe.spec.max_episode_steps)
            self.action_space = copy.deepcopy(probe.action_space)
            self.discrete = isinstance(self.action_space, gym.spaces.Discrete)
        finally:
            probe.close()
        self.reset_counters()

    def reset_counters(self) -> None:
        self._counters = {
            "candidate_pairs": 0,
            "environment_instances": 0,
            "state_restoration_steps": 0,
            "agent_environment_rollouts": 0,
            "rollout_environment_steps": 0,
            "policy_inference_calls": 0,
        }

    def resource_counters(self) -> dict[str, int]:
        result = dict(self._counters)
        result["total_environment_steps"] = (
            result["state_restoration_steps"]
            + result["rollout_environment_steps"])
        return result

    def cases(self, split: str = "evaluation") -> list[dict[str, Any]]:
        return self.archive.select(split, None, None)

    def _branch(self, case: dict[str, Any], transform: str | None,
                require_rollout: bool, rollout_steps: int | None = None,
                noise_stream: int = 0):
        self._counters["environment_instances"] += 1
        if case.get("source_type") == "trajectory":
            self._counters["state_restoration_steps"] += max(
                0, int(case.get("trajectory_step", 0)))
        environment = make_environment(self.config)
        try:
            observation = restore_case(environment, case, self.archive.root)
            set_transition_noise_stream(environment, noise_stream)
            parameters: dict[str, Any] = {}
            if transform is None:
                self.adapter.prepare_as_initial(environment, observation)
            else:
                transform_number = {"perturbation": 1, "translation": 2, "scaling": 3}[transform]
                rng = np.random.default_rng(
                    int(self.config["relation_seed"]) + case["index"] * 17
                    + transform_number)
                observation, parameters = self.adapter.transform(
                    environment, observation, transform, rng,
                    self.config["transforms"], self.statistics)
            action = policy_action(self.policy, observation, environment.action_space)
            self._counters["policy_inference_calls"] += 1
            branch_rollout = (
                rollout(environment, self.policy, observation,
                        self.maximum_steps if rollout_steps is None
                        else min(self.maximum_steps, int(rollout_steps)))
                if require_rollout else None)
            if branch_rollout is not None:
                self._counters["agent_environment_rollouts"] += 1
                self._counters["rollout_environment_steps"] += branch_rollout.length
                self._counters["policy_inference_calls"] += branch_rollout.length
            return action, branch_rollout, parameters
        finally:
            environment.close()

    def evaluate(self, case: dict[str, Any], relation: str,
                 include_source_trajectory: bool = False,
                 source_trajectory_steps: int | None = None) -> CandidateResult:
        self._counters["candidate_pairs"] += 1
        if relation not in self.rules:
            raise ValueError(f"No fitted rule for {relation}")
        rule = self.rules[relation]
        if not rule.get("active", True):
            raise ValueError(f"{relation} is inactive/non-evaluable under the fitted rules")
        threshold = float(rule["pair_threshold"])
        multistep = (include_source_trajectory or relation in {
            "MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5"})
        # Single-step MRs need only the first k states for E2. Multi-step MRs
        # still run the full source trajectory required by their output relation.
        source_limit = (source_trajectory_steps
                        if include_source_trajectory and relation.startswith("MR1")
                        else None)
        source_action, source_rollout, _ = self._branch(
            case, None, multistep, source_limit)
        metadata: dict[str, Any] = {}
        if include_source_trajectory:
            assert source_rollout is not None
            # This private value is consumed by SA-TCG's diversity objective.
            # It is intentionally excluded from the persisted JSON trace.
            metadata["_source_trajectory"] = normalized_state_sequence(
                source_rollout, self.state_scale)

        if relation.startswith("MR1"):
            transform = TRANSFORM_BY_RELATION[relation]
            follow_action, _, parameters = self._branch(case, transform, False)
            raw_score = action_distance(source_action, follow_action, self.discrete)
            source_length = followup_length = None
            metadata.update(transform=transform, transform_parameters=parameters)
        elif relation == "MR2":
            assert source_rollout is not None
            _, identity, _ = self._branch(case, None, True, noise_stream=0)
            assert identity is not None
            source_length, followup_length = source_rollout.length, identity.length
            if source_rollout.length < 2 or identity.length < 1:
                return CandidateResult(
                    relation, None, threshold, False, False,
                    source_length, followup_length,
                    {"undefined_reason": "no_valid_i_gt_j_pair"},
                )
            raw_score, i, j = mr2_reward_difference(
                source_rollout, identity,
                float(self.config["mr2"]["source_fraction"]),
                float(self.config["mr2"]["followup_fraction"]),
            )
            metadata.update(source_step_i=i, followup_step_j=j)
        elif relation.startswith("MR3"):
            assert source_rollout is not None
            transform = TRANSFORM_BY_RELATION[relation]
            _, followup, parameters = self._branch(case, transform, True)
            assert followup is not None
            compliance = self.config.get("assumption_compliance", {})
            comparison = compliance.get("mr3_mode_comparison", "exact")
            if (compliance.get("require_same_mode_sequence", False)
                    and not same_mode_sequence(
                        source_rollout.modes, followup.modes, comparison)):
                return CandidateResult(
                    relation, None, threshold, False, False,
                    source_rollout.length, followup.length,
                    {
                        "transform": transform,
                        "transform_parameters": parameters,
                        "undefined_reason":
                            f"mr3_mode_incompatible:{comparison}",
                    },
                )
            left = normalized_state_sequence(source_rollout, self.state_scale)
            right = normalized_state_sequence(followup, self.state_scale)
            ks, distances = tail_distance_curve(left, right)
            best = int(np.argmin(distances))
            raw_score = float(distances[best])
            source_length, followup_length = source_rollout.length, followup.length
            metadata.update(transform=transform, transform_parameters=parameters,
                            best_k=int(ks[best]))
        elif relation == "MR4":
            assert source_rollout is not None
            left = normalized_state_sequence(source_rollout, self.state_scale)
            repeats = []
            for stream in identity_repeat_streams(self.config):
                _, repeated, _ = self._branch(
                    case, None, True, noise_stream=int(stream))
                assert repeated is not None
                repeats.append(repeated)
            raw_score = max(
                sequence_rmse(
                    left, normalized_state_sequence(repeated, self.state_scale))
                for repeated in repeats
            )
            source_length = source_rollout.length
            followup_length = repeats[0].length
            metadata.update(identity_replicates=len(repeats))
        else:
            if relation != "MR5":
                raise ValueError(f"Unknown relation: {relation}")
            assert source_rollout is not None
            repeats = []
            for stream in identity_repeat_streams(self.config):
                _, repeated, _ = self._branch(
                    case, None, True, noise_stream=int(stream))
                assert repeated is not None
                repeats.append(repeated)
            source_rewards = mr5_reward_sequence(
                source_rollout.rewards, self.config)
            raw_score = max(
                sequence_rmse(
                    source_rewards,
                    mr5_reward_sequence(repeated.rewards, self.config), True)
                for repeated in repeats
            )
            source_length = source_rollout.length
            followup_length = repeats[0].length
            metadata.update(identity_replicates=len(repeats))

        # The v2 evaluation protocol uses >= consistently during fitting and
        # held-out evaluation. Search baselines must use the identical event.
        violated = float(raw_score) >= threshold
        return CandidateResult(
            relation, float(raw_score), threshold, violated, True,
            source_length, followup_length, metadata)
