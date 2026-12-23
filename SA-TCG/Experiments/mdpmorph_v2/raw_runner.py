from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import gymnasium as gym
import numpy as np

from mdpmorph_mrs.adapters import adapter_for
from mdpmorph_mrs.assumption_env import (
    apply_assumption_compliance, mode_signature, same_mode_sequence,
    set_transition_noise_replay, set_transition_noise_stream,
)
from mdpmorph_mrs.core import (
    RELATION_IDS, TRANSFORM_BY_RELATION, ObservationStatistics, Rollout,
    action_distance, copy_observation, flatten_observation, mr2_reward_difference,
    normalized_state_sequence, sequence_rmse, tail_distance_curve,
)
from .common import effective_scale, identity_repeat_streams, mr5_reward_sequence


class ZeroPolicy:
    def __init__(self, action_space):
        self.action_space = action_space

    def predict(self, observation, deterministic=True):
        if isinstance(self.action_space, gym.spaces.Discrete):
            return 0, None
        return np.zeros(self.action_space.shape, dtype=self.action_space.dtype), None


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_environment(env_id: str) -> None:
    if env_id.startswith("Fetch"):
        import gymnasium_robotics
        gym.register_envs(gymnasium_robotics)
    if env_id.startswith("parking"):
        import highway_env  # noqa: F401


def make_environment(config: dict[str, Any]):
    register_environment(str(config["env_id"]))
    env = gym.make(config["env_id"], **config.get("env_kwargs", {}))
    return apply_assumption_compliance(env, config)


def import_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_policy(model_path: str, policy_kind: str, config: dict[str, Any], env_root: Path, environment):
    if policy_kind == "zero" or model_path == "zero":
        return ZeroPolicy(environment.action_space), {"kind": "zero", "path": None, "sha256": None}
    path = Path(model_path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    kind = policy_kind
    if kind == "auto":
        kind = "model_mutant" if path.suffix.lower() == ".pt" else "sb3"
    if kind == "sb3":
        sys.path.insert(0, str(env_root))
        try:
            # Import custom feature classes before deserializing FetchReach policies.
            feature_file = env_root / "features.py"
            if feature_file.exists():
                import_from_path("features", feature_file)
            from stable_baselines3 import A2C, SAC
            policy = {"A2C": A2C, "SAC": SAC}[config["algorithm"]].load(
                path, env=environment, device="cpu")
        finally:
            if sys.path and sys.path[0] == str(env_root):
                sys.path.pop(0)
    elif kind == "model_mutant":
        configured_loader = config.get("model_mutant_loader")
        candidates = ([(env_root / configured_loader).resolve()] if configured_loader else [])
        candidates.append(env_root / "mutations.py")
        candidates.extend(env_root.glob("mutation_suite*/policy_mutants.py"))
        candidates.extend(env_root.glob("mutation_suite*/model_mutants.py"))
        module_path = next((candidate for candidate in candidates if candidate.exists()), None)
        if module_path is None:
            raise FileNotFoundError(f"No mutant loader found below {env_root}")
        sys.path.insert(0, str(module_path.parent))
        sys.path.insert(0, str(env_root))
        try:
            module = import_from_path(f"mdpmorph_mutant_{config['name'].replace('-', '_')}", module_path)
            policy = module.MutantPolicy.load(path)
        finally:
            for candidate in (str(env_root), str(module_path.parent)):
                if candidate in sys.path:
                    sys.path.remove(candidate)
    else:
        raise ValueError(f"Unknown policy kind: {kind}")
    return policy, {"kind": kind, "path": str(path), "sha256": file_sha256(path)}


def load_statistics(manifest_path: Path) -> ObservationStatistics:
    manifest = read_json(manifest_path)
    schema = manifest["observation_schema"]["parts"]
    slices = {name: slice(int(value["flat_slice"][0]), int(value["flat_slice"][1]))
              for name, value in schema.items()}
    values = manifest["selected_observation_statistics"]
    return ObservationStatistics(
        slices,
        np.asarray(values["minimum"], dtype=float), np.asarray(values["q01"], dtype=float),
        np.asarray(values["median"], dtype=float), np.asarray(values["q99"], dtype=float),
        np.asarray(values["maximum"], dtype=float),
    )


class CaseArchive:
    def __init__(self, archive_path: Path):
        self.archive_path = archive_path
        self.root = archive_path.parent
        with np.load(archive_path) as data:
            self.data = {key: np.array(data[key]) for key in data.files}
        self.parts = sorted(key[5:] for key in self.data if key.startswith("obs__"))

    def __len__(self):
        return len(self.data["reset_seed"])

    def case(self, index: int) -> dict[str, Any]:
        observation = {part: self.data[f"obs__{part}"][index].copy() for part in self.parts}
        if self.parts == ["observation"]:
            observation = observation["observation"]
        return {
            "index": index,
            "case_id": f"case_{index:05d}",
            "suite_id": int(self.data["suite_id"][index]),
            "split": str(self.data["split"][index]),
            "source_type": str(self.data.get("source_type", np.full(len(self), "reset"))[index]),
            "reset_seed": int(self.data["reset_seed"][index]),
            "trajectory_file": str(self.data.get("trajectory_file", np.full(len(self), ""))[index]),
            "trajectory_step": int(self.data.get("trajectory_step", np.full(len(self), -1))[index]),
            "stored_observation": observation,
        }

    def select(self, split: str, suite_id: int | None, limit: int | None) -> list[dict[str, Any]]:
        result = []
        for index in range(len(self)):
            case = self.case(index)
            if split != "all" and case["split"] != split:
                continue
            if suite_id is not None and case["suite_id"] != suite_id:
                continue
            result.append(case)
            if limit is not None and len(result) >= limit:
                break
        return result


def restore_case(env, case: dict[str, Any], archive_root: Path) -> Any:
    observation, _ = env.reset(seed=case["reset_seed"])
    set_transition_noise_replay(env, True)
    try:
        if case["source_type"] == "trajectory":
            trajectory_path = (archive_root / case["trajectory_file"]).resolve()
            with np.load(trajectory_path) as trajectory:
                actions = np.asarray(trajectory["action"])
            step = case["trajectory_step"]
            if step < 0 or step > len(actions):
                raise ValueError(f"Invalid trajectory step {step} for {trajectory_path}")
            for executed_steps, action in enumerate(actions[:step], start=1):
                if isinstance(env.action_space, gym.spaces.Discrete):
                    action = int(np.asarray(action).item())
                observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    if executed_steps < step:
                        raise RuntimeError(f"Trajectory ended before source step {step}: {trajectory_path}")
                    break
        stored = flatten_observation(case["stored_observation"])
        replayed = flatten_observation(observation)
        maximum_error = float(np.max(np.abs(stored - replayed)))
        if not np.allclose(stored, replayed, rtol=0.0, atol=2e-5):
            raise RuntimeError(f"Source case replay mismatch for {case['case_id']}: {maximum_error}")
    finally:
        set_transition_noise_replay(env, False)
    return copy_observation(observation)


def policy_action(policy, observation, action_space):
    action = policy.predict(observation, deterministic=True)[0]
    if isinstance(action_space, gym.spaces.Discrete):
        return int(np.asarray(action).item())
    return np.clip(np.asarray(action, dtype=action_space.dtype), action_space.low, action_space.high)


def rollout(env, policy, initial_observation, maximum_steps: int) -> Rollout:
    observation = copy_observation(initial_observation)
    states = [copy_observation(observation)]
    actions: list[np.ndarray] = []
    rewards: list[float] = []
    terminated = truncated = False
    modes = [mode_signature(env)]
    for _ in range(maximum_steps):
        action = policy_action(policy, observation, env.action_space)
        observation, reward, terminated, truncated, _ = env.step(action)
        states.append(copy_observation(observation))
        actions.append(np.asarray(action).copy())
        rewards.append(float(reward))
        modes.append(mode_signature(env))
        if terminated or truncated:
            break
    return Rollout(states, actions, np.asarray(rewards, dtype=np.float64), bool(terminated), bool(truncated), modes)


def relations_from_argument(value: str) -> list[str]:
    if value.lower() == "all":
        return list(RELATION_IDS)
    result = [item.strip().upper() for item in value.split(",") if item.strip()]
    unknown = sorted(set(result) - set(RELATION_IDS))
    if unknown:
        raise ValueError(f"Unknown relations: {unknown}")
    return result


def execute(config_path: Path, model_path: str, policy_kind: str, output: Path,
            split: str, suite_id: int | None, limit: int | None,
            relation_ids: list[str], save_trajectories: bool) -> None:
    config = read_json(config_path)
    env_root = config_path.parents[1]
    archive_path = (config_path.parent / config["source_cases"]).resolve()
    manifest_path = archive_path.parent / "manifest.json"
    archive = CaseArchive(archive_path)
    statistics = load_statistics(manifest_path)
    state_scale = effective_scale(statistics, config)
    adapter = adapter_for(config["name"])
    cases = archive.select(split, suite_id, limit)
    if not cases:
        raise ValueError("No source cases match the requested split/suite")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.mkdir(parents=True)
    curves_dir = output / "curves"
    if save_trajectories:
        curves_dir.mkdir()
    probe_env = make_environment(config)
    try:
        policy, policy_metadata = load_policy(model_path, policy_kind, config, env_root, probe_env)
        maximum_steps = int(config.get("maximum_steps") or probe_env.spec.max_episode_steps)
        action_space = copy.deepcopy(probe_env.action_space)
        discrete = isinstance(action_space, gym.spaces.Discrete)
    finally:
        probe_env.close()

    def execute_branch(case: dict[str, Any], transform: str | None,
                       require_rollout: bool, noise_stream: int = 0
                       ) -> tuple[Any, Any, Rollout | None, dict[str, Any]]:
        # A fresh simulator instance prevents one transformed Box2D/MuJoCo state
        # from contaminating a later independent execution of the same test case.
        branch_env = make_environment(config)
        try:
            observation = restore_case(branch_env, case, archive.root)
            set_transition_noise_stream(branch_env, noise_stream)
            parameters: dict[str, Any] = {}
            if transform is None:
                adapter.prepare_as_initial(branch_env, observation)
            else:
                rng = np.random.default_rng(int(config["relation_seed"]) + case["index"] * 17
                                            + {"perturbation": 1, "translation": 2, "scaling": 3}[transform])
                observation, parameters = adapter.transform(
                    branch_env, observation, transform, rng, config["transforms"], statistics)
            action = policy_action(policy, observation, branch_env.action_space)
            branch_rollout = rollout(branch_env, policy, observation, maximum_steps) if require_rollout else None
            return observation, action, branch_rollout, parameters
        finally:
            branch_env.close()

    try:
        rows: list[dict[str, Any]] = []
        for ordinal, case in enumerate(cases):
            source_observation, source_action, source_rollout, _ = execute_branch(case, None, True)
            assert source_rollout is not None

            identity_rollout = None
            if "MR2" in relation_ids:
                _, _, identity_rollout, _ = execute_branch(case, None, True, 0)

            repeat_rollouts: list[Rollout] = []
            if any(relation in relation_ids for relation in ("MR4", "MR5")):
                for stream in identity_repeat_streams(config):
                    _, _, repeated, _ = execute_branch(case, None, True, int(stream))
                    assert repeated is not None
                    repeat_rollouts.append(repeated)

            transformed: dict[str, tuple[Any, Rollout | None, dict[str, Any]]] = {}
            for relation, transform in TRANSFORM_BY_RELATION.items():
                if relation not in relation_ids:
                    continue
                if transform not in transformed:
                    require_followup_rollout = {
                        "perturbation": "MR3.1", "translation": "MR3.2", "scaling": "MR3.3"
                    }[transform] in relation_ids
                    follow_observation, _, follow_rollout, parameters = execute_branch(
                        case, transform, require_followup_rollout)
                    transformed[transform] = (follow_observation, follow_rollout, parameters)

            common = {"case_id": case["case_id"], "case_index": case["index"],
                      "suite_id": case["suite_id"], "split": case["split"],
                      "source_type": case["source_type"], "source_length": source_rollout.length}
            for relation in relation_ids:
                row = dict(common, relation=relation, threshold_applied=False,
                           applicable=True, forced_violation=False)
                if relation.startswith("MR1"):
                    transform = TRANSFORM_BY_RELATION[relation]
                    follow_observation, _, parameters = transformed[transform]
                    follow_action = policy_action(policy, follow_observation, action_space)
                    row.update(transform=transform, transform_parameters=parameters,
                               raw_score=action_distance(source_action, follow_action, discrete),
                               score_definition="action_mismatch_0_or_1" if discrete else "euclidean_action_distance")
                elif relation == "MR2":
                    assert identity_rollout is not None
                    if source_rollout.length < 2 or identity_rollout.length < 1:
                        # The domain {i,j | i>j} is empty. This pair cannot
                        # evaluate MR2 and must not be turned into a violation.
                        row.update(transform="identity", followup_length=identity_rollout.length,
                                   source_step_i=None, followup_step_j=None, raw_score=None,
                                   applicable=False,
                                   undefined_reason="no_valid_i_gt_j_pair",
                                   score_definition="minimum_cumulative_reward_difference_over_all_i_gt_j")
                    else:
                        value, i, j = mr2_reward_difference(
                            source_rollout, identity_rollout,
                            float(config["mr2"]["source_fraction"]), float(config["mr2"]["followup_fraction"]))
                        row.update(transform="identity", followup_length=identity_rollout.length,
                                   source_step_i=i, followup_step_j=j, raw_score=value,
                                   score_definition="minimum_cumulative_reward_difference_over_all_i_gt_j")
                elif relation.startswith("MR3"):
                    transform = TRANSFORM_BY_RELATION[relation]
                    _, follow_rollout, parameters = transformed[transform]
                    assert follow_rollout is not None
                    compliance = config.get("assumption_compliance", {})
                    comparison = compliance.get("mr3_mode_comparison", "exact")
                    if (compliance.get("require_same_mode_sequence", False)
                            and not same_mode_sequence(
                                source_rollout.modes, follow_rollout.modes, comparison)):
                        row.update(transform=transform, transform_parameters=parameters,
                                   followup_length=follow_rollout.length, raw_score=None,
                                   applicable=False,
                                   undefined_reason=f"mr3_mode_incompatible:{comparison}",
                                   score_definition="minimum_normalized_tail_rmse")
                    else:
                        left = normalized_state_sequence(source_rollout, state_scale)
                        right = normalized_state_sequence(follow_rollout, state_scale)
                        ks, distances = tail_distance_curve(left, right)
                        best = int(np.argmin(distances))
                        row.update(transform=transform, transform_parameters=parameters,
                                   followup_length=follow_rollout.length, raw_score=float(distances[best]),
                                   best_k=int(ks[best]), score_definition="minimum_normalized_tail_rmse")
                        if save_trajectories:
                            curve_path = curves_dir / f"{case['case_id']}_{relation.replace('.', '_')}.npz"
                            np.savez_compressed(curve_path, k=ks, distance=distances)
                            row["curve_file"] = os.path.relpath(curve_path, output)
                elif relation == "MR4":
                    assert repeat_rollouts
                    left = normalized_state_sequence(source_rollout, state_scale)
                    scores = [
                        sequence_rmse(left, normalized_state_sequence(repeated, state_scale))
                        for repeated in repeat_rollouts
                    ]
                    row.update(transform="identity", followup_length=repeat_rollouts[0].length,
                               raw_score=max(scores), identity_replicates=len(repeat_rollouts),
                               score_definition="maximum_normalized_state_sequence_rmse_across_repeats")
                elif relation == "MR5":
                    assert repeat_rollouts
                    source_rewards = mr5_reward_sequence(source_rollout.rewards, config)
                    scores = [
                        sequence_rmse(
                            source_rewards, mr5_reward_sequence(repeated.rewards, config), True)
                        for repeated in repeat_rollouts
                    ]
                    row.update(transform="identity", followup_length=repeat_rollouts[0].length,
                               raw_score=max(scores), identity_replicates=len(repeat_rollouts),
                               score_definition=(
                                   "maximum_" + config.get("repeatability", {}).get(
                                       "mr5_reward_sequence", "immediate"
                                   ) + "_reward_sequence_rmse_across_repeats"
                               ))
                rows.append(row)
            print(f"[{config['name']}] completed {ordinal + 1}/{len(cases)} source cases", flush=True)
    finally:
        pass

    results_path = output / "raw_relation_values.jsonl"
    with results_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(output / "manifest.json", {
        "protocol": "MT4DRL_Extension Section 4.2",
        "environment": config["name"], "env_id": config["env_id"],
        "relations": relation_ids, "relation_count": len(relation_ids),
        "source_case_count": len(cases), "result_row_count": len(rows),
        "split": split, "suite_id": suite_id, "thresholds_applied": False,
        "policy": policy_metadata,
        "assumption_compliance": config.get("assumption_compliance", {"enabled": False}),
        "repeatability": config.get("repeatability", {
            "identity_noise_mode": "common", "identity_replicates": 1}),
        "source_cases": str(archive_path), "source_cases_sha256": file_sha256(archive_path),
        "distance_definitions": {
            "MR1_continuous": "Euclidean action distance", "MR1_discrete": "0 equal, 1 unequal",
            "MR2": "Minimum signed cumulative reward difference over every valid i>j",
            "MR3": "Minimum normalized RMSE over all feasible aligned final tails",
            "MR4": "Maximum normalized aligned state-sequence RMSE across configured repeats",
            "MR5": "Maximum aligned reward-sequence RMSE across configured repeats",
        },
        "important": "Raw relation values only. No threshold, pass/fail, violation, or mutant-killed label is produced.",
        "files": {"results": results_path.name, "mr3_curves_saved": save_trajectories},
    })


def main(default_config: Path | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect v2 raw MR scores without applying thresholds")
    parser.add_argument("--config", type=Path, default=default_config, required=default_config is None)
    parser.add_argument("--model", required=True, help="SB3 .zip, model-level .pt, or literal 'zero' for smoke tests")
    parser.add_argument("--policy-kind", choices=["auto", "sb3", "model_mutant", "zero"], default="auto")
    parser.add_argument("--relations", default="all", help="all or comma-separated MR IDs")
    parser.add_argument("--split", choices=["threshold_train", "evaluation", "all"], default="evaluation")
    parser.add_argument("--suite-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-mr3-curves", action="store_true")
    arguments = parser.parse_args()
    execute(arguments.config.resolve(), arguments.model, arguments.policy_kind,
            arguments.output.resolve(), arguments.split, arguments.suite_id,
            arguments.limit, relations_from_argument(arguments.relations), arguments.save_mr3_curves)


if __name__ == "__main__":
    main()
