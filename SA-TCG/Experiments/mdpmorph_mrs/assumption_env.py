"""Evaluation-only environment controls for the three MDPMorph assumptions.

The wrapper preserves observations, actions, and physical dynamics used by the
trained policy.  It removes discontinuous terminal/collision bonuses from the
reward signal and exposes the hybrid physics mode.  Paired MR executions can
then be restricted to the same mode sequence instead of treating a contact or
termination switch as evidence of an agent fault.
"""

from __future__ import annotations

import copy
from typing import Any

import gymnasium as gym
import numpy as np


def _contact_pairs(unwrapped: Any) -> tuple[tuple[int, int], ...]:
    data = getattr(unwrapped, "data", None)
    if data is None or not hasattr(data, "contact"):
        return ()
    pairs = []
    for index in range(int(getattr(data, "ncon", 0))):
        contact = data.contact[index]
        pairs.append(tuple(sorted((int(contact.geom1), int(contact.geom2)))))
    return tuple(sorted(set(pairs)))


class AssumptionCompliantWrapper(gym.Wrapper):
    """Make inference reproducible and expose a piecewise-Lipschitz domain."""

    def __init__(self, env: gym.Env, environment_name: str, settings: dict[str, Any]):
        super().__init__(env)
        self.environment_name = environment_name
        self.settings = copy.deepcopy(settings)
        self._previous_observation: Any = None
        self._previous_biped_shaping: float | None = None
        self._last_terminal_mode = "active"
        self._transition_noise_rng = np.random.default_rng(0)
        self._transition_noise_seed = 0
        self._transition_noise_stream_stride = int(
            self.settings.get("transition_noise", {}).get("stream_stride", 1000003)
        )
        self._transition_noise_step = 0
        self._transition_noise_suspended = False

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        seed = kwargs.get("seed")
        if seed is not None:
            self.action_space.seed(int(seed) + 1)
            self.observation_space.seed(int(seed) + 2)
        noise_seed = int(seed or 0) + int(
            self.settings.get("transition_noise", {}).get("seed_offset", 700001)
        )
        self._transition_noise_seed = noise_seed
        self._transition_noise_rng = np.random.default_rng(noise_seed)
        self._transition_noise_step = 0
        self._transition_noise_suspended = False
        self._previous_observation = copy.deepcopy(observation)
        self._last_terminal_mode = "active"
        if self.environment_name == "BipedalWalker":
            u = self.unwrapped
            self._previous_biped_shaping = (
                130.0 * float(u.hull.position[0]) / 30.0
                - 5.0 * abs(float(u.hull.angle))
            )
        info = dict(info)
        info["assumption_mode"] = self.assumption_mode()
        info["transition_noise_enabled"] = self._transition_noise_enabled()
        info["transition_noise_seed"] = noise_seed
        return observation, info

    def _transition_noise_enabled(self) -> bool:
        noise = self.settings.get("transition_noise", {})
        return bool(noise.get("enabled", False))

    def set_transition_noise_replay(self, replaying: bool) -> None:
        """Pause noise for historical replay, then restart its paired sequence."""
        self._transition_noise_suspended = bool(replaying)
        if not replaying:
            self._transition_noise_rng = np.random.default_rng(self._transition_noise_seed)
            self._transition_noise_step = 0

    def set_transition_noise_stream(self, stream_id: int) -> None:
        """Select a deterministic transition-noise stream for formal inference.

        Stream zero preserves the common-random-number behavior used by the
        source/follow-up relations. Positive stream identifiers support the
        repeated executions required by MR4/MR5 without introducing policy,
        observation, or action noise.
        """
        if self._transition_noise_suspended:
            raise RuntimeError("Cannot change the transition-noise stream during case replay")
        stream = int(stream_id)
        if stream < 0:
            raise ValueError("transition-noise stream id must be non-negative")
        seed = self._transition_noise_seed + stream * self._transition_noise_stream_stride
        self._transition_noise_rng = np.random.default_rng(seed)
        self._transition_noise_step = 0

    def _uniform(self, magnitudes: Any) -> np.ndarray:
        bounds = np.asarray(magnitudes, dtype=np.float64)
        return self._transition_noise_rng.uniform(-bounds, bounds)

    def _apply_transition_noise(self) -> float:
        """Inject bounded exogenous process noise after action selection.

        The disturbance is applied to the simulator state immediately before the
        deterministic dynamics update.  It is therefore part of the transition
        kernel, rather than action noise or observation noise.  Fresh environment
        instances reset with the same seed receive the same complete noise
        sequence, which implements common random numbers for an MR pair.
        """
        if not self._transition_noise_enabled() or self._transition_noise_suspended:
            return 0.0
        settings = self.settings["transition_noise"]
        if settings.get("distribution", "uniform") != "uniform":
            raise ValueError("Only bounded uniform transition noise is supported")
        name = self.environment_name
        u = self.unwrapped
        applied: list[float] = []

        if name == "CartPole":
            delta = self._uniform(settings["state_delta"])
            u.state = np.asarray(u.state, dtype=np.float64) + delta
            applied.extend(delta.tolist())
        elif name == "LunarLander":
            force = self._uniform(settings["force"])
            torque = float(self._uniform([settings["torque"]])[0])
            u.lander.ApplyForceToCenter(tuple(force), True)
            u.lander.ApplyTorque(torque, True)
            applied.extend(force.tolist()); applied.append(torque)
        elif name == "BipedalWalker":
            force = self._uniform(settings["force"])
            torque = float(self._uniform([settings["torque"]])[0])
            u.hull.ApplyForceToCenter(tuple(force), True)
            u.hull.ApplyTorque(torque, True)
            applied.extend(force.tolist()); applied.append(torque)
        elif name == "HalfCheetah":
            bound = float(settings["qvel_delta"])
            delta = self._transition_noise_rng.uniform(-bound, bound, size=np.asarray(u.data.qvel).shape)
            qpos = np.array(u.data.qpos, copy=True)
            qvel = np.array(u.data.qvel, copy=True) + delta
            u.set_state(qpos, qvel)
            applied.extend(delta.tolist())
        elif name == "FetchReachDense":
            bound = float(settings["qvel_delta"])
            qvel = np.asarray(u.data.qvel)
            delta = self._transition_noise_rng.uniform(-bound, bound, size=qvel.shape)
            qvel[...] = qvel + delta
            applied.extend(delta.reshape(-1).tolist())
        elif name == "Highway-Parking":
            vehicle = u.controlled_vehicles[0]
            position_delta = self._uniform(settings["position_delta"])
            speed_delta = float(self._uniform([settings["speed_delta"]])[0])
            heading_delta = float(self._uniform([settings["heading_delta"]])[0])
            vehicle.position = np.asarray(vehicle.position, dtype=np.float64) + position_delta
            vehicle.speed = float(vehicle.speed + speed_delta)
            vehicle.heading = float((vehicle.heading + heading_delta + np.pi) % (2 * np.pi) - np.pi)
            applied.extend(position_delta.tolist()); applied.extend([speed_delta, heading_delta])
        else:
            raise ValueError(f"No transition-noise injector for {name}")

        self._transition_noise_step += 1
        return float(np.max(np.abs(applied))) if applied else 0.0

    @staticmethod
    def _lunar_shaping(observation: Any) -> float:
        state = np.asarray(observation, dtype=np.float64)
        return float(
            -100.0 * np.hypot(state[0], state[1])
            -100.0 * np.hypot(state[2], state[3])
            -100.0 * abs(state[4])
        )

    def _continuous_reward(self, observation: Any, action: Any, raw_reward: float) -> float:
        name = self.environment_name
        if name == "LunarLander":
            previous = self._lunar_shaping(self._previous_observation)
            current = self._lunar_shaping(observation)
            control = np.asarray(action, dtype=np.float64).reshape(-1)
            main = max(float(control[0]), 0.0)
            side = max(abs(float(control[1])) - 0.5, 0.0) / 0.5
            return current - previous - 0.30 * main - 0.03 * side
        if name == "BipedalWalker":
            u = self.unwrapped
            shaping = 130.0 * float(u.hull.position[0]) / 30.0 - 5.0 * abs(float(u.hull.angle))
            previous = shaping if self._previous_biped_shaping is None else self._previous_biped_shaping
            self._previous_biped_shaping = shaping
            control_cost = 0.00035 * 80.0 * float(np.sum(np.abs(np.asarray(action, dtype=np.float64))))
            return shaping - previous - control_cost
        if name == "Highway-Parking" and isinstance(observation, dict):
            achieved = np.asarray(observation["achieved_goal"], dtype=np.float64).reshape(-1)
            desired = np.asarray(observation["desired_goal"], dtype=np.float64).reshape(-1)
            weights = np.asarray(
                self.settings.get("parking_reward_weights", [1.0, 0.3, 0.0, 0.0, 0.02, 0.02]),
                dtype=np.float64,
            )
            width = min(len(achieved), len(desired), len(weights))
            order = float(self.settings.get("parking_reward_p", 2.0))
            return -float(np.linalg.norm(weights[:width] * (achieved[:width] - desired[:width]), ord=order))
        # CartPole's constant reward, HalfCheetah's velocity/control reward, and
        # FetchReachDense's negative Euclidean goal distance are already continuous.
        return float(raw_reward)

    def step(self, action):
        if isinstance(self.action_space, gym.spaces.Box):
            action = np.clip(np.asarray(action, dtype=self.action_space.dtype),
                             self.action_space.low, self.action_space.high)
        noise_linf = self._apply_transition_noise()
        observation, raw_reward, terminated, truncated, info = self.env.step(action)
        reward = self._continuous_reward(observation, action, float(raw_reward))
        info = dict(info)
        info["raw_environment_reward"] = float(raw_reward)
        info["assumption_continuous_reward"] = float(reward)
        if terminated:
            if bool(info.get("is_success", False)):
                self._last_terminal_mode = "success"
            elif bool(getattr(getattr(self.unwrapped, "vehicle", None), "crashed", False)):
                self._last_terminal_mode = "collision"
            else:
                self._last_terminal_mode = "terminated"
        elif truncated:
            self._last_terminal_mode = "time_limit"
        else:
            self._last_terminal_mode = "active"
        self._previous_observation = copy.deepcopy(observation)
        info["assumption_mode"] = self.assumption_mode()
        info["transition_noise_enabled"] = self._transition_noise_enabled()
        info["transition_noise_step"] = self._transition_noise_step
        info["transition_noise_linf"] = noise_linf
        return observation, reward, terminated, truncated, info

    def assumption_mode(self) -> tuple[Any, ...]:
        name = self.environment_name
        u = self.unwrapped
        if name == "CartPole":
            return ("cartpole", self._last_terminal_mode)
        if name == "LunarLander":
            contacts = tuple(int(bool(getattr(leg, "ground_contact", False))) for leg in u.legs)
            return ("lunar", *contacts, self._last_terminal_mode)
        if name == "BipedalWalker":
            contacts = tuple(int(bool(getattr(leg, "ground_contact", False))) for leg in u.legs)
            return ("biped", *contacts, self._last_terminal_mode)
        if name == "Highway-Parking":
            crashed = int(bool(getattr(getattr(u, "vehicle", None), "crashed", False)))
            return ("parking", crashed, self._last_terminal_mode)
        if name in {"HalfCheetah", "FetchReachDense"}:
            return (name, _contact_pairs(u), self._last_terminal_mode)
        return (name, self._last_terminal_mode)


def apply_assumption_compliance(env: gym.Env, config: dict[str, Any]) -> gym.Env:
    settings = config.get("assumption_compliance", {})
    if not settings.get("enabled", False):
        return env
    return AssumptionCompliantWrapper(env, str(config["name"]), settings)


def mode_signature(env: gym.Env) -> tuple[Any, ...]:
    current: Any = env
    while current is not None:
        method = getattr(current, "assumption_mode", None)
        if callable(method):
            return tuple(method())
        current = getattr(current, "env", None)
    return ("unrestricted",)


def set_transition_noise_replay(env: gym.Env, replaying: bool) -> None:
    """Tell the assumption wrapper whether source-state replay is in progress."""
    current: Any = env
    while current is not None:
        method = getattr(current, "set_transition_noise_replay", None)
        if callable(method):
            method(replaying)
            return
        current = getattr(current, "env", None)


def set_transition_noise_stream(env: gym.Env, stream_id: int) -> None:
    """Select the formal-inference transition-noise stream on a wrapped env."""
    current: Any = env
    while current is not None:
        method = getattr(current, "set_transition_noise_stream", None)
        if callable(method):
            method(stream_id)
            return
        current = getattr(current, "env", None)


def _terminal_class(modes: Any) -> Any:
    values = list(modes or [])
    if not values:
        return None
    final = values[-1]
    if isinstance(final, (tuple, list)) and final:
        return final[-1]
    return final


def same_mode_sequence(left: Any, right: Any, comparison: str = "exact") -> bool:
    """Check the pre-registered MR3 dynamics-mode compatibility rule.

    ``exact`` preserves the strict legacy rule. ``terminal_class`` ignores
    simulator-level contact identities and retains pairs only when the original
    source and follow-up executions have the same task-level terminal outcome.
    The latter is intended for an original-agent eligibility mask, not for
    choosing cases from mutant behavior.
    """
    if comparison == "exact":
        return list(left or []) == list(right or [])
    if comparison == "terminal_class":
        return _terminal_class(left) is not None and _terminal_class(left) == _terminal_class(right)
    raise ValueError(f"Unknown MR3 mode comparison: {comparison}")
