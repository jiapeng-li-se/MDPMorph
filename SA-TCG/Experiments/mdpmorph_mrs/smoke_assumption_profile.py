from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from .assumption_env import mode_signature
from .core import flatten_observation
from .runner import make_environment


def zero_action(space):
    if isinstance(space, gym.spaces.Discrete):
        return 0
    return np.zeros(space.shape, dtype=space.dtype)


def one_step(config, seed: int):
    env = make_environment(config)
    try:
        observation, _ = env.reset(seed=seed)
        initial = flatten_observation(observation)
        action = zero_action(env.action_space)
        following, reward, terminated, truncated, info = env.step(action)
        return {
            "initial": initial,
            "following": flatten_observation(following),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "mode": mode_signature(env),
            "has_raw_reward": "raw_environment_reward" in info,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not config.get("assumption_compliance", {}).get("enabled", False):
        raise AssertionError("assumption_compliance is not enabled")
    left = one_step(config, 20261004)
    right = one_step(config, 20261004)
    np.testing.assert_allclose(left["initial"], right["initial"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(left["following"], right["following"], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(left["reward"], right["reward"], rtol=0.0, atol=1e-10)
    if left["mode"] != right["mode"] or not left["has_raw_reward"]:
        raise AssertionError("mode/reward audit metadata is not reproducible")
    print(json.dumps({
        "environment": config["name"], "status": "passed",
        "reward": left["reward"], "mode": left["mode"],
    }, default=str))


if __name__ == "__main__":
    main()
