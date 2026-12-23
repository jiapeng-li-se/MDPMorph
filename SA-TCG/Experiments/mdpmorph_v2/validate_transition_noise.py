from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from mdpmorph_v2.raw_runner import make_environment
from mdpmorph_mrs.runner import CaseArchive, restore_case


def flatten(value: Any) -> np.ndarray:
    if isinstance(value, dict):
        return np.concatenate([np.asarray(value[key], dtype=np.float64).reshape(-1)
                               for key in sorted(value)])
    return np.asarray(value, dtype=np.float64).reshape(-1)


def neutral_action(space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Discrete):
        return 0
    if isinstance(space, gym.spaces.Box):
        return np.zeros(space.shape, dtype=space.dtype)
    raise TypeError(f"Unsupported action space: {type(space).__name__}")


def validate(config_path: Path, steps: int, replay_cases: int) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config.get("assumption_compliance", {})
    noise = settings.get("transition_noise", {})
    if settings.get("zero_transition_noise") is not False or not noise.get("enabled"):
        raise ValueError("Config does not enable non-zero state-transition noise")
    archive_path = (config_path.parent / config["source_cases"]).resolve()
    archive = CaseArchive(archive_path)
    selected = archive.select("evaluation", None, replay_cases) if replay_cases else []
    left = make_environment(config)
    right = make_environment(config)
    try:
        left_obs, left_info = left.reset(seed=123456)
        right_obs, right_info = right.reset(seed=123456)
        if not np.array_equal(flatten(left_obs), flatten(right_obs)):
            raise AssertionError("Same reset seed did not reproduce the initial state")
        maxima: list[float] = []
        for _ in range(steps):
            action = neutral_action(left.action_space)
            left_obs, left_reward, left_terminated, left_truncated, left_info = left.step(action)
            right_obs, right_reward, right_terminated, right_truncated, right_info = right.step(action)
            if not np.array_equal(flatten(left_obs), flatten(right_obs)):
                raise AssertionError("Same seed did not reproduce the paired transition trajectory")
            if float(left_reward) != float(right_reward):
                raise AssertionError("Same seed did not reproduce the paired reward sequence")
            if left_info.get("transition_noise_linf") != right_info.get("transition_noise_linf"):
                raise AssertionError("Same seed did not reproduce the transition-noise sequence")
            maxima.append(float(left_info.get("transition_noise_linf", 0.0)))
            if (left_terminated, left_truncated) != (right_terminated, right_truncated):
                raise AssertionError("Same seed produced different termination outcomes")
            if left_terminated or left_truncated:
                break
        if not maxima or max(maxima) <= 0.0:
            raise AssertionError("No non-zero transition disturbance was applied")
        replayed = 0
        for case in selected:
            replay_env = make_environment(config)
            try:
                restore_case(replay_env, case, archive.root)
                replayed += 1
            finally:
                replay_env.close()
        return {
            "environment": config["name"],
            "status": "passed",
            "protocol": settings.get("protocol"),
            "steps_checked": len(maxima),
            "maximum_applied_noise_linf": max(maxima),
            "same_seed_pair_reproduced": True,
            "stored_source_cases_replayed_without_noise": replayed,
            "policy_action_noise": False,
            "observation_noise": False,
        }
    finally:
        left.close()
        right.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke-test bounded non-zero transition noise and paired reproducibility"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--replay-cases", type=int, default=0)
    arguments = parser.parse_args()
    print(json.dumps(validate(arguments.config.resolve(), arguments.steps, arguments.replay_cases), indent=2))


if __name__ == "__main__":
    main()
