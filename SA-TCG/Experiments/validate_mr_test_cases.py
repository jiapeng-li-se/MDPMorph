"""Validate MR source-test-case structure and deterministic seed replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from generate_mr_test_cases import import_environment_registration, observation_parts, read_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--replay-samples", type=int, default=25)
    args = parser.parse_args()
    config_path = args.config.resolve()
    root = config_path.parent
    config = read_json(config_path)
    manifest = read_json(root / "manifest.json")
    archive_path = root / "source_test_cases.npz"
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert digest == manifest["files"]["archive_sha256"]

    with np.load(archive_path) as data:
        seeds = data["reset_seed"]
        suites = data["suite_id"]
        split = data["split"]
        strata = data["sampling_stratum"]
        observation_arrays = {key[5:]: data[key] for key in data.files if key.startswith("obs__")}
        assert len(seeds) == 5000
        assert np.sum(split == "threshold_train") == 4000
        assert np.sum(split == "evaluation") == 1000
        source_type = data["source_type"] if "source_type" in data.files else np.full(len(seeds), "reset", dtype="U10")
        trajectory_file = data["trajectory_file"] if "trajectory_file" in data.files else np.full(len(seeds), "", dtype="U1")
        trajectory_step = data["trajectory_step"] if "trajectory_step" in data.files else np.full(len(seeds), -1, dtype=np.int32)
        train_reset = set(seeds[(split == "threshold_train") & (source_type == "reset")])
        eval_reset = set(seeds[(split == "evaluation") & (source_type == "reset")])
        assert not train_reset & eval_reset
        train_trajectories = set(trajectory_file[(split == "threshold_train") & (source_type == "trajectory")])
        eval_trajectories = set(trajectory_file[(split == "evaluation") & (source_type == "trajectory")])
        assert not train_trajectories & eval_trajectories
        for suite_id in range(50):
            mask = suites == suite_id
            assert int(mask.sum()) == 100
            assert int(np.sum(strata[mask] == "random")) == 50
            assert int(np.sum(strata[mask] == "boundary")) == 30
            assert int(np.sum(strata[mask] == "diversity")) == 20

        import_environment_registration(str(config["env_id"]))
        env = gym.make(config["env_id"], **config.get("env_kwargs", {}))
        sample_positions = np.linspace(0, len(seeds) - 1, args.replay_samples, dtype=int)
        maximum_error = 0.0
        try:
            for position in sample_positions:
                if source_type[position] == "reset":
                    observation, _ = env.reset(seed=int(seeds[position]))
                    replay = observation_parts(observation)
                else:
                    path = (root / str(trajectory_file[position])).resolve()
                    with np.load(path) as trajectory:
                        if "obs_observation" in trajectory.files:
                            replay = {key[4:]: np.asarray(trajectory[key][trajectory_step[position]], dtype=np.float32).reshape(-1)
                                      for key in sorted(trajectory.files) if key.startswith("obs_")}
                        else:
                            replay = {"observation": np.asarray(trajectory["observation"][trajectory_step[position]], dtype=np.float32).reshape(-1)}
                            for key in ("achieved_goal", "desired_goal"):
                                if key in trajectory.files:
                                    replay[key] = np.asarray(trajectory[key][trajectory_step[position]], dtype=np.float32).reshape(-1)
                assert set(replay) == set(observation_arrays)
                for key, value in replay.items():
                    difference = float(np.max(np.abs(value - observation_arrays[key][position])))
                    maximum_error = max(maximum_error, difference)
                    if not np.allclose(value, observation_arrays[key][position], rtol=0.0, atol=1e-7):
                        raise AssertionError(f"Replay mismatch at case {position}, key {key}: {difference}")
        finally:
            env.close()
    print(json.dumps({
        "env_id": config["env_id"], "status": "valid", "cases": 5000,
        "threshold_train": 4000, "evaluation": 1000,
        "replayed_samples": args.replay_samples, "maximum_replay_error": maximum_error,
    }))


if __name__ == "__main__":
    main()
