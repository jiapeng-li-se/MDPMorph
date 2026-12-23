from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from .adapters import adapter_for
from .core import (
    RELATION_IDS, TRANSFORM_BY_RELATION, Rollout, action_distance,
    mr2_reward_difference, normalized_state_sequence, sequence_rmse,
    tail_distance_curve,
)
from .runner import (
    CaseArchive, file_sha256, load_policy, load_statistics, make_environment,
    policy_action, read_json, restore_case, rollout, write_json,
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


def execute(config_path: Path, thresholds_path: Path, model_path: str,
            policy_kind: str, output: Path, split: str = "evaluation",
            suite_id: int | None = None) -> None:
    configure_cpu_threads()
    config = read_json(config_path)
    thresholds_payload = read_json(thresholds_path)
    thresholds = {relation: float(thresholds_payload["thresholds"][relation]) for relation in RELATION_IDS}
    env_root = config_path.parents[1]
    archive_path = (config_path.parent / config["source_cases"]).resolve()
    archive = CaseArchive(archive_path)
    statistics = load_statistics(archive_path.parent / "manifest.json")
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
    finally:
        probe_env.close()

    def execute_branch(case: dict[str, Any], transform: str | None,
                       require_rollout: bool) -> tuple[Any, Any, Rollout | None]:
        branch_env = make_environment(config)
        try:
            observation = restore_case(branch_env, case, archive.root)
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
        alive = set(RELATION_IDS)
        status = {
            relation: {
                "suite_id": current_suite, "relation": relation, "killed": False,
                "first_violation_case_id": None, "first_violation_case_index": None,
                "first_raw_score": None, "forced_violation": False,
                "evaluated_pairs": 0, "suite_size": len(suite_cases),
            } for relation in RELATION_IDS
        }
        for ordinal, case in enumerate(suite_cases, 1):
            if not alive:
                break
            multistep_alive = any(r in alive for r in ("MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5"))
            _, source_action, source_rollout = execute_branch(case, None, multistep_alive)
            identity_rollout = None
            if any(r in alive for r in ("MR2", "MR4", "MR5")):
                _, _, identity_rollout = execute_branch(case, None, True)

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
                        raw_score, forced = None, True
                    else:
                        raw_score, _, _ = mr2_reward_difference(source_rollout, identity_rollout)
                elif relation.startswith("MR3"):
                    assert source_rollout is not None
                    transform = TRANSFORM_BY_RELATION[relation]
                    follow_rollout = transformed[transform][2]
                    assert follow_rollout is not None
                    left = normalized_state_sequence(source_rollout, statistics.robust_scale)
                    right = normalized_state_sequence(follow_rollout, statistics.robust_scale)
                    _, distances = tail_distance_curve(left, right)
                    raw_score = float(np.min(distances))
                elif relation == "MR4":
                    assert source_rollout is not None and identity_rollout is not None
                    left = normalized_state_sequence(source_rollout, statistics.robust_scale)
                    right = normalized_state_sequence(identity_rollout, statistics.robust_scale)
                    raw_score = sequence_rmse(left, right)
                else:
                    assert relation == "MR5" and source_rollout is not None and identity_rollout is not None
                    raw_score = sequence_rmse(source_rollout.rewards, identity_rollout.rewards, True)
                status[relation]["evaluated_pairs"] += 1
                violation = forced or float(raw_score) >= thresholds[relation]
                if violation:
                    status[relation].update(
                        killed=True, first_violation_case_id=case["case_id"],
                        first_violation_case_index=case["index"], first_raw_score=raw_score,
                        forced_violation=forced,
                    )
                    alive.remove(relation)
            if ordinal % 10 == 0 or not alive:
                print(
                    f"[{config['name']}] suite {current_suite}: {ordinal}/{len(suite_cases)} cases, "
                    f"{len(RELATION_IDS) - len(alive)}/9 MRs killed",
                    flush=True,
                )
        decisions.extend(status[relation] for relation in RELATION_IDS)

    write_json(output / "fast_kill_decisions.json", {
        "environment": config["name"], "evaluation_mode": "exact_ms_fast",
        "thresholds": thresholds, "decisions": decisions,
    })
    write_json(output / "manifest.json", {
        "protocol": "MT4DRL_Extension Sections 6.4/6.5 Exact-MS Fast",
        "environment": config["name"], "env_id": config["env_id"],
        "relations": list(RELATION_IDS), "relation_count": len(RELATION_IDS),
        "source_case_count": len(cases), "decision_count": len(decisions),
        "split": split, "suite_id": suite_id, "evaluation_mode": "exact_ms_fast",
        "policy": policy_metadata, "source_cases": str(archive_path),
        "source_cases_sha256": file_sha256(archive_path),
        "thresholds_path": str(thresholds_path), "thresholds_sha256": file_sha256(thresholds_path),
        "exact_for": "per-suite per-MR killed/not-killed decisions and mutation scores",
        "not_available": "complete failure-detection rate over all pairs after first violation",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact mutation-score evaluation with per-MR early stopping")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--policy-kind", choices=["auto", "sb3", "model_mutant", "zero"], default="auto")
    parser.add_argument("--split", choices=["evaluation"], default="evaluation")
    parser.add_argument("--suite-id", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    execute(args.config.resolve(), args.thresholds.resolve(), args.model, args.policy_kind,
            args.output.resolve(), args.split, args.suite_id)


if __name__ == "__main__":
    main()
