"""Environment creation and auditable, deterministic policy evaluation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

gym.register_envs(gymnasium_robotics)
ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def make_env(env_id="FetchReachDense-v4", render_mode=None):
    # Official dense reward, four-dimensional action and 50-step horizon unchanged.
    return gym.make(env_id, render_mode=render_mode)


def wilson_interval(successes, count):
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [float(min(p, max(0.0, center - radius))),
            float(max(p, min(1.0, center + radius)))]


def evaluate(model, output_dir, episodes=200, seed_start=20000,
             env_id="FetchReachDense-v4", save_trajectories=True, reset_fn=None):
    """Evaluate on fixed reset seeds. None means uniform random actions.

    Success at the LAST step is the primary metric; ever-success is separate.
    Official task continues after success, so never stop an episode early.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if save_trajectories:
        (output / "trajectories").mkdir(exist_ok=True)
    env = make_env(env_id)
    rows = []
    try:
        for episode in range(episodes):
            seed = seed_start + episode
            obs, _ = env.reset(seed=seed) if reset_fn is None else reset_fn(env, episode)
            rng = np.random.default_rng(seed + 1000000)
            data = env.unwrapped.data
            initial = {"initial_" + name: np.array(getattr(data, name), copy=True)
                       for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat")}
            initial["initial_time"] = np.array(data.time)
            observations = [obs["observation"].copy()]
            achieved = [obs["achieved_goal"].copy()]
            desired = [obs["desired_goal"].copy()]
            actions, rewards, successes, terminated_flags, truncated_flags = [], [], [], [], []
            while True:
                if model is None:
                    action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
                else:
                    action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                observations.append(obs["observation"].copy())
                achieved.append(obs["achieved_goal"].copy())
                desired.append(obs["desired_goal"].copy())
                actions.append(action.copy())
                rewards.append(float(reward))
                successes.append(bool(info["is_success"]))
                terminated_flags.append(terminated)
                truncated_flags.append(truncated)
                if terminated or truncated:
                    break
            distances = np.linalg.norm(np.array(achieved) - np.array(desired), axis=1)
            indices = np.flatnonzero(successes)
            rows.append({
                "episode": episode, "seed": seed, "return": sum(rewards),
                "length": len(rewards), "final_success": int(successes[-1]),
                "ever_success": int(any(successes)),
                "first_success_step": int(indices[0] + 1) if len(indices) else -1,
                "final_distance_m": float(distances[-1]),
                "mean_distance_m": float(distances[1:].mean()),
                "success_fraction": float(np.mean(successes)),
                "last_10_success_fraction": float(np.mean(successes[-10:])),
            })
            if save_trajectories:
                np.savez_compressed(output / "trajectories" / f"episode_{episode:04d}.npz",
                                    observation=observations, achieved_goal=achieved,
                                    desired_goal=desired, action=actions, reward=rewards,
                                    success=successes, terminated=terminated_flags,
                                    truncated=truncated_flags, seed=seed, **initial)
    finally:
        env.close()
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    count = sum(row["final_success"] for row in rows)
    summary = {
        "episodes": episodes, "seed_start": seed_start,
        "policy": "random_uniform" if model is None else "deterministic_sac",
        "final_success_rate": count / episodes,
        "final_success_wilson_95ci": wilson_interval(count, episodes),
        "ever_success_rate": float(np.mean([r["ever_success"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "std_return": float(np.std([r["return"] for r in rows])),
        "mean_final_distance_m": float(np.mean([r["final_distance_m"] for r in rows])),
        "mean_last_10_success_fraction": float(np.mean([r["last_10_success_fraction"] for r in rows])),
    }
    write_json(output / "summary.json", summary)
    return summary
