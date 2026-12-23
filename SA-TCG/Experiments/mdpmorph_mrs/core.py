from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


RELATION_IDS = (
    "MR1.1", "MR1.2", "MR1.3", "MR2",
    "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5",
)
TRANSFORM_BY_RELATION = {
    "MR1.1": "perturbation", "MR1.2": "translation", "MR1.3": "scaling",
    "MR3.1": "perturbation", "MR3.2": "translation", "MR3.3": "scaling",
}


def observation_parts(observation: Any) -> dict[str, np.ndarray]:
    if isinstance(observation, dict):
        return {str(k): np.asarray(observation[k], dtype=np.float64).reshape(-1)
                for k in sorted(observation)}
    return {"observation": np.asarray(observation, dtype=np.float64).reshape(-1)}


def flatten_observation(observation: Any) -> np.ndarray:
    parts = observation_parts(observation)
    return np.concatenate([parts[key] for key in sorted(parts)])


def copy_observation(observation: Any) -> Any:
    if isinstance(observation, dict):
        return {key: np.array(value, copy=True) for key, value in observation.items()}
    return np.array(observation, copy=True)


@dataclass(frozen=True)
class ObservationStatistics:
    part_slices: dict[str, slice]
    minimum: np.ndarray
    q01: np.ndarray
    median: np.ndarray
    q99: np.ndarray
    maximum: np.ndarray

    @property
    def robust_scale(self) -> np.ndarray:
        return np.maximum(self.q99 - self.q01, 1e-6)

    def part(self, name: str, field: str) -> np.ndarray:
        return np.asarray(getattr(self, field)[self.part_slices[name]], dtype=np.float64)


@dataclass
class Rollout:
    states: list[Any]
    actions: list[np.ndarray]
    rewards: np.ndarray
    terminated: bool
    truncated: bool
    modes: list[Any] | None = None

    @property
    def length(self) -> int:
        return int(len(self.rewards))


def normalized_state_sequence(rollout: Rollout, scale: np.ndarray) -> np.ndarray:
    values = np.stack([flatten_observation(state) for state in rollout.states])
    return values / np.maximum(np.asarray(scale, dtype=np.float64), 1e-6)


def pad_terminal(sequence: np.ndarray, length: int, value: float | None = None) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float64)
    if len(sequence) >= length:
        return sequence[:length]
    if sequence.ndim == 1:
        fill = float(sequence[-1] if value is None and len(sequence) else (value or 0.0))
        padding = np.full(length - len(sequence), fill, dtype=np.float64)
    else:
        fill = sequence[-1] if value is None and len(sequence) else np.full(sequence.shape[1:], value or 0.0)
        padding = np.repeat(np.asarray(fill)[None, ...], length - len(sequence), axis=0)
    return np.concatenate([sequence, padding], axis=0)


def sequence_rmse(left: np.ndarray, right: np.ndarray, reward_sequence: bool = False) -> float:
    """Aligned full-sequence distance used by MR4/MR5.

    State sequences are padded with their terminal state. Reward sequences are
    zero-padded because no reward is received after termination.
    """
    length = max(len(left), len(right))
    left_padded = pad_terminal(left, length, 0.0 if reward_sequence else None)
    right_padded = pad_terminal(right, length, 0.0 if reward_sequence else None)
    return float(np.sqrt(np.mean(np.square(left_padded - right_padded))))


def tail_distance_curve(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return D for every feasible MR3 tail, where k means k+1 final states."""
    maximum_k = min(len(left), len(right)) - 1
    if maximum_k < 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    ks = np.arange(maximum_k + 1, dtype=np.int32)
    distances = np.empty(maximum_k + 1, dtype=np.float64)
    for k in ks:
        count = int(k) + 1
        distances[k] = np.sqrt(np.mean(np.square(left[-count:] - right[-count:])))
    return ks, distances


def action_distance(source_action: Any, follow_action: Any, discrete: bool) -> float:
    left = np.asarray(source_action)
    right = np.asarray(follow_action)
    if discrete:
        return float(not np.array_equal(left, right))
    return float(np.linalg.norm(left.astype(np.float64) - right.astype(np.float64)))


def mr2_reward_difference(source: Rollout, follow: Rollout,
                          source_fraction: float | None = None,
                          follow_fraction: float | None = None) -> tuple[float, int, int]:
    """Return the existential MR2 statistic from Section 4.2.

    MR2 is satisfied when *some* pair ``i > j`` has
    ``sum(follow[0:j]) - sum(source[0:i]) < tau``.  Therefore its scalar
    statistic is the minimum over every legal pair.  The two fraction
    arguments are retained only so older environment configuration files remain
    loadable; they no longer select a single pair.
    """
    if source.length < 2 or follow.length < 1:
        raise ValueError("MR2 requires a source rollout of at least two rewards")
    source_cumulative = np.cumsum(source.rewards, dtype=np.float64)
    follow_cumulative = np.cumsum(follow.rewards, dtype=np.float64)
    best_value = np.inf
    best_i = best_j = -1
    # Track the smallest follow-up prefix available under j < i.  This is
    # equivalent to enumerating all pairs but is linear in trajectory length.
    prefix_minimum = np.inf
    prefix_argmin = -1
    for i in range(1, source.length):
        newly_legal_j = min(i - 1, follow.length - 1)
        if follow_cumulative[newly_legal_j] < prefix_minimum:
            prefix_minimum = float(follow_cumulative[newly_legal_j])
            prefix_argmin = int(newly_legal_j)
        candidate = prefix_minimum - float(source_cumulative[i])
        if candidate < best_value:
            best_value = candidate
            best_i, best_j = int(i), prefix_argmin
    if best_j < 0:
        raise ValueError("Unable to select MR2 indices satisfying i > j")
    return float(best_value), best_i, best_j
