from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from mdpmorph_mrs.adapters import adapter_for
from mdpmorph_mrs.assumption_env import same_mode_sequence, set_transition_noise_stream
from mdpmorph_mrs.core import (
    RELATION_IDS, TRANSFORM_BY_RELATION, Rollout, action_distance,
    mr2_reward_difference, normalized_state_sequence, sequence_rmse,
    tail_distance_curve,
)
from mdpmorph_mrs.runner import (
    CaseArchive, file_sha256, load_policy, load_statistics, make_environment,
    policy_action, read_json, restore_case, rollout, write_json,
)
from .common import (
    effective_scale, identity_repeat_streams, mr5_reward_sequence,
    wrap_runtime_fault,
)


def configure_cpu_threads() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except ImportError:
        pass


def load_mr3_eligibility(config_path: Path, config: dict[str, Any],
                         archive_hash: str) -> tuple[dict[str, set[str]] | None, str | None]:
    value = config.get("mr3_eligibility_file")
    if not value:
        return None, None
    path = (config_path.parent / value).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"MR3 original-agent eligibility file is missing: {path}. "
            "Run the MR3Eligibility stage first.")
    payload = read_json(path)
    if payload.get("uses_mutants") is not False:
        raise ValueError("MR3 eligibility must be generated without mutant outputs")
    if payload.get("source_cases_sha256") != archive_hash:
        raise ValueError("MR3 eligibility and evaluation use different source cases")
    relations = {
        relation: {str(case_id) for case_id in payload.get("eligible_case_ids", {}).get(relation, [])}
        for relation in ("MR3.1", "MR3.2", "MR3.3")
    }
    return relations, file_sha256(path)


def execute(config_path: Path, thresholds_path: Path, model_path: str,
            policy_kind: str, output: Path, split: str = "evaluation",
            suite_id: int | None = None, runtime_fault: str = "none",
            fault_severity: float = 0.0, fault_seed: int = 0) -> None:
    configure_cpu_threads()
    config = read_json(config_path)
    thresholds_payload = read_json(thresholds_path)
    rules = thresholds_payload["rules"]
    thresholds = {relation: float(rules[relation]["pair_threshold"]) for relation in RELATION_IDS}
    required = {relation: int(rules[relation]["required_violations"]) for relation in RELATION_IDS}
    active = {relation: bool(rules[relation].get("active", True)) for relation in RELATION_IDS}
    env_root = config_path.parents[1]
    archive_path = (config_path.parent / config["source_cases"]).resolve()
    archive_hash = file_sha256(archive_path)
    expected_archive_hash = thresholds_payload.get("source_cases_sha256")
    if expected_archive_hash and expected_archive_hash != archive_hash:
        raise ValueError("Suite rules and evaluation cases use different source archives")
    archive = CaseArchive(archive_path)
    mr3_eligibility, mr3_eligibility_hash = load_mr3_eligibility(
        config_path, config, archive_hash)
    statistics = load_statistics(archive_path.parent / "manifest.json")
    state_scale = effective_scale(statistics, config)
    adapter = adapter_for(config["name"])
    cases = archive.select(split, suite_id, None)
    if not cases:
        raise ValueError("No source cases match the requested split/suite")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.mkdir(parents=True)

    probe_env = make_environment(config)
    try:
        policy, policy_metadata = load_policy(model_path, policy_kind, config, env_root, probe_env)
        maximum_steps = int(config.get("maximum_steps") or probe_env.spec.max_episode_steps)
        action_space = copy.deepcopy(probe_env.action_space)
        discrete = isinstance(action_space, gym.spaces.Discrete)
        policy = wrap_runtime_fault(
            policy, runtime_fault, fault_severity, fault_seed, action_space, statistics)
        policy_metadata["runtime_fault"] = {
            "name": runtime_fault, "severity": float(fault_severity), "seed": int(fault_seed)}
    finally:
        probe_env.close()

    def execute_branch(case: dict[str, Any], transform: str | None,
                       require_rollout: bool, noise_stream: int = 0
                       ) -> tuple[Any, Any, Rollout | None]:
        branch_env = make_environment(config)
        try:
            observation = restore_case(branch_env, case, archive.root)
            set_transition_noise_stream(branch_env, noise_stream)
            if transform is None:
                adapter.prepare_as_initial(branch_env, observation)
            else:
                rng = np.random.default_rng(
                    int(config["relation_seed"]) + case["index"] * 17
                    + {"perturbation": 1, "translation": 2, "scaling": 3}[transform]
                )
                observation, _ = adapter.transform(
                    branch_env, observation, transform, rng, config["transforms"], statistics)
            action = policy_action(policy, observation, branch_env.action_space)
            branch_rollout = rollout(branch_env, policy, observation, maximum_steps) if require_rollout else None
            return observation, action, branch_rollout
        finally:
            branch_env.close()

    suites: dict[int, list[dict[str, Any]]] = {}
    for case in cases:
        suites.setdefault(int(case["suite_id"]), []).append(case)
    decisions: list[dict[str, Any]] = []
    for current_suite, suite_cases in sorted(suites.items()):
        alive = {relation for relation in RELATION_IDS if active[relation]}
        status = {
            relation: {
                "suite_id": current_suite, "relation": relation, "killed": False,
                "first_violation_case_id": None, "first_violation_case_index": None,
                "first_raw_score": None, "forced_violation": False,
                "evaluated_pairs": 0, "inapplicable_pairs": 0, "violating_pairs": 0,
                "required_violations": required[relation],
                "pair_threshold": thresholds[relation],
                "active": active[relation], "suite_size": len(suite_cases),
                "decision_reason": "inactive" if not active[relation] else None,
            } for relation in RELATION_IDS
        }
        for ordinal, case in enumerate(suite_cases, 1):
            if not alive:
                break
            multistep_alive = any(r in alive for r in ("MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5"))
            _, source_action, source_rollout = execute_branch(case, None, multistep_alive)
            identity_rollout = None
            if "MR2" in alive:
                _, _, identity_rollout = execute_branch(case, None, True, 0)

            repeat_rollouts: list[Rollout] = []
            if any(r in alive for r in ("MR4", "MR5")):
                for stream in identity_repeat_streams(config):
                    _, _, repeated = execute_branch(case, None, True, int(stream))
                    assert repeated is not None
                    repeat_rollouts.append(repeated)

            transformed: dict[str, tuple[Any, Any, Rollout | None]] = {}
            for relation, transform in TRANSFORM_BY_RELATION.items():
                if transform in transformed:
                    continue
                paired_mr1 = {"perturbation": "MR1.1", "translation": "MR1.2", "scaling": "MR1.3"}[transform]
                paired_mr3 = {"perturbation": "MR3.1", "translation": "MR3.2", "scaling": "MR3.3"}[transform]
                if paired_mr1 not in alive and paired_mr3 not in alive:
                    continue
                transformed[transform] = execute_branch(case, transform, paired_mr3 in alive)

            for relation in tuple(sorted(alive)):
                forced = False
                if relation.startswith("MR1"):
                    transform = TRANSFORM_BY_RELATION[relation]
                    raw_score = action_distance(source_action, transformed[transform][1], discrete)
                elif relation == "MR2":
                    assert source_rollout is not None and identity_rollout is not None
                    if source_rollout.length < 2 or identity_rollout.length < 1:
                        status[relation]["inapplicable_pairs"] += 1
                        continue
                    else:
                        raw_score, _, _ = mr2_reward_difference(source_rollout, identity_rollout)
                elif relation.startswith("MR3"):
                    assert source_rollout is not None
                    transform = TRANSFORM_BY_RELATION[relation]
                    follow_rollout = transformed[transform][2]
                    assert follow_rollout is not None
                    if mr3_eligibility is not None:
                        applicable = case["case_id"] in mr3_eligibility[relation]
                    else:
                        compliance = config.get("assumption_compliance", {})
                        comparison = compliance.get("mr3_mode_comparison", "exact")
                        applicable = not compliance.get("require_same_mode_sequence", False) or same_mode_sequence(
                            source_rollout.modes, follow_rollout.modes, comparison)
                    if not applicable:
                        status[relation]["inapplicable_pairs"] += 1
                        continue
                    left = normalized_state_sequence(source_rollout, state_scale)
                    right = normalized_state_sequence(follow_rollout, state_scale)
                    _, distances = tail_distance_curve(left, right)
                    raw_score = float(np.min(distances))
                elif relation == "MR4":
                    assert source_rollout is not None and repeat_rollouts
                    left = normalized_state_sequence(source_rollout, state_scale)
                    raw_score = max(
                        sequence_rmse(left, normalized_state_sequence(repeated, state_scale))
                        for repeated in repeat_rollouts
                    )
                else:
                    assert relation == "MR5" and source_rollout is not None and repeat_rollouts
                    source_rewards = mr5_reward_sequence(source_rollout.rewards, config)
                    raw_score = max(
                        sequence_rmse(
                            source_rewards, mr5_reward_sequence(repeated.rewards, config), True)
                        for repeated in repeat_rollouts
                    )
                status[relation]["evaluated_pairs"] += 1
                violation = float(raw_score) >= thresholds[relation]
                if violation:
                    status[relation]["violating_pairs"] += 1
                if status[relation]["violating_pairs"] >= required[relation]:
                    status[relation].update(
                        killed=True, first_violation_case_id=case["case_id"],
                        first_violation_case_index=case["index"], first_raw_score=raw_score,
                        forced_violation=forced, decision_reason="required_violations_reached",
                    )
                    alive.remove(relation)
                elif status[relation]["violating_pairs"] + (len(suite_cases) - ordinal) < required[relation]:
                    status[relation]["decision_reason"] = "insufficient_remaining_pairs"
                    alive.remove(relation)
            if ordinal % 10 == 0 or not alive:
                print(
                    f"[{config['name']}] suite {current_suite}: {ordinal}/{len(suite_cases)} cases, "
                    f"{sum(int(status[r]['killed']) for r in RELATION_IDS)}/9 MRs killed",
                    flush=True,
                )
        for relation in alive:
            status[relation]["decision_reason"] = "suite_exhausted"
        decisions.extend(status[relation] for relation in RELATION_IDS)

    write_json(output / "fast_kill_decisions.json", {
        "environment": config["name"], "evaluation_mode": "suite_k_of_n_v2",
        "rules": rules, "decisions": decisions,
    })
    write_json(output / "manifest.json", {
        "protocol": "MDPMorph v2 suite-calibrated k-of-n evaluation",
        "environment": config["name"], "env_id": config["env_id"],
        "relations": list(RELATION_IDS), "relation_count": len(RELATION_IDS),
        "source_case_count": len(cases), "decision_count": len(decisions),
        "split": split, "suite_id": suite_id, "evaluation_mode": "suite_k_of_n_v2",
        "policy": policy_metadata, "source_cases": str(archive_path),
        "source_cases_sha256": archive_hash,
        "thresholds_path": str(thresholds_path), "thresholds_sha256": file_sha256(thresholds_path),
        "exact_for": "per-suite per-MR k-of-n killed/not-killed decisions and mutation scores",
        "runtime_fault": policy_metadata["runtime_fault"],
        "assumption_compliance": config.get("assumption_compliance", {"enabled": False}),
        "repeatability": config.get("repeatability", {
            "identity_noise_mode": "common", "identity_replicates": 1}),
        "mr3_eligibility": {
            "file": config.get("mr3_eligibility_file"),
            "sha256": mr3_eligibility_hash,
            "fixed_from_original_agent": mr3_eligibility is not None,
        },
        "not_available": "complete pair-level failure rate after the required violation count is reached",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact v2 suite-level k-of-n MR evaluation")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--policy-kind", choices=["auto", "sb3", "model_mutant", "zero"], default="auto")
    parser.add_argument("--split", choices=["evaluation"], default="evaluation")
    parser.add_argument("--suite-id", type=int)
    parser.add_argument("--runtime-fault", choices=["none", "stochastic_policy", "action_noise", "observation_noise"], default="none")
    parser.add_argument("--fault-severity", type=float, default=0.0)
    parser.add_argument("--fault-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    execute(args.config.resolve(), args.thresholds.resolve(), args.model, args.policy_kind,
            args.output.resolve(), args.split, args.suite_id, args.runtime_fault,
            args.fault_severity, args.fault_seed)


if __name__ == "__main__":
    main()
