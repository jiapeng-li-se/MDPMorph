from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from mdpmorph_mrs.core import ObservationStatistics


def identity_repeat_streams(config: dict[str, Any]) -> list[int]:
    """Return pre-registered transition-noise streams for MR4/MR5 repeats."""
    settings = config.get("repeatability", {})
    mode = settings.get("identity_noise_mode", "common")
    repeats = int(settings.get("identity_replicates", 1))
    if repeats < 1:
        raise ValueError("repeatability.identity_replicates must be at least one")
    if mode == "common":
        return [0]
    if mode == "independent_transition_streams":
        return list(range(1, repeats + 1))
    raise ValueError(f"Unknown repeatability.identity_noise_mode: {mode}")


def mr5_reward_sequence(rewards: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Return the reward curve selected for the MR5 distance."""
    values = np.asarray(rewards, dtype=np.float64)
    mode = config.get("repeatability", {}).get("mr5_reward_sequence", "immediate")
    if mode == "immediate":
        return values
    if mode == "cumulative_prefix":
        return np.cumsum(values, dtype=np.float64)
    raise ValueError(f"Unknown repeatability.mr5_reward_sequence: {mode}")


def effective_scale(statistics: ObservationStatistics, config: dict[str, Any]) -> np.ndarray:
    """Return a stable per-dimension scale without near-constant blow-ups."""
    robust = np.asarray(statistics.q99 - statistics.q01, dtype=np.float64)
    physical = np.asarray(statistics.maximum - statistics.minimum, dtype=np.float64)
    settings = config.get("normalization", {})
    absolute_floor = float(settings.get("absolute_floor", 1e-6))
    range_floor = float(settings.get("physical_range_floor_fraction", 0.0))
    scale = np.maximum(robust, np.maximum(physical * range_floor, absolute_floor))
    for index, value in settings.get("fixed_scale", {}).items():
        scale[int(index)] = float(value)
    return scale


def _noisy_observation(observation: Any, statistics: ObservationStatistics,
                       rng: np.random.Generator, severity: float) -> Any:
    if isinstance(observation, dict):
        result = {}
        for key, value in observation.items():
            array = np.asarray(value)
            scale = statistics.part(str(key), "q99") - statistics.part(str(key), "q01")
            scale = np.maximum(scale, 1e-6).reshape(array.shape)
            result[key] = (array + rng.normal(0.0, severity * scale)).astype(array.dtype)
        return result
    array = np.asarray(observation)
    scale = np.maximum(statistics.q99 - statistics.q01, 1e-6).reshape(array.shape)
    return (array + rng.normal(0.0, severity * scale)).astype(array.dtype)


class RuntimeFaultPolicy:
    """Evaluation-only wrappers for repeatability-related runtime faults.

    These wrappers are kept separate from the 120 training/model mutants and
    must be reported as an additional fault-inspired evaluation.
    """

    def __init__(self, base: Any, fault: str, severity: float, seed: int,
                 action_space: gym.Space, statistics: ObservationStatistics):
        self.base = base
        self.fault = fault.lower()
        self.severity = float(severity)
        self.rng = np.random.default_rng(int(seed))
        self.action_space = action_space
        self.statistics = statistics

    def predict(self, observation: Any, deterministic: bool = True):
        if self.fault == "stochastic_policy":
            return self.base.predict(observation, deterministic=False)
        target = observation
        if self.fault == "observation_noise":
            target = _noisy_observation(
                observation, self.statistics, self.rng, self.severity)
        action, state = self.base.predict(target, deterministic=True)
        if self.fault == "action_noise":
            if isinstance(self.action_space, gym.spaces.Discrete):
                if self.rng.random() < self.severity:
                    action = int(self.rng.integers(self.action_space.n))
            else:
                action = np.asarray(action, dtype=np.float64)
                width = np.asarray(self.action_space.high) - np.asarray(self.action_space.low)
                action = np.clip(
                    action + self.rng.normal(0.0, self.severity * width),
                    self.action_space.low, self.action_space.high,
                ).astype(self.action_space.dtype)
        return action, state


def wrap_runtime_fault(policy: Any, fault: str | None, severity: float, seed: int,
                       action_space: gym.Space, statistics: ObservationStatistics) -> Any:
    if not fault or fault.lower() == "none":
        return policy
    if fault.lower() not in {"stochastic_policy", "action_noise", "observation_noise"}:
        raise ValueError(f"Unknown runtime fault: {fault}")
    return RuntimeFaultPolicy(policy, fault, severity, seed, action_space, statistics)
