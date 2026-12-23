from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from .core import ObservationStatistics, copy_observation, observation_parts


def _clip(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(values, low), high)


def _generic_target(source: Any, part_name: str, indices: list[int], transform: str,
                    rng: np.random.Generator, settings: dict[str, Any],
                    stats: ObservationStatistics) -> tuple[Any, dict[str, Any]]:
    result = copy_observation(source)
    parts = observation_parts(source)
    current = parts[part_name].copy()
    index = np.asarray(indices, dtype=np.int64)
    scale = stats.part(part_name, "q99") - stats.part(part_name, "q01")
    scale = np.maximum(scale, 1e-6)
    if transform == "perturbation":
        delta = rng.normal(0.0, float(settings["perturbation_fraction"]) * scale[index])
        current[index] += delta
        parameters = {"delta": delta.tolist()}
    elif transform == "translation":
        direction = np.resize(np.asarray(settings.get("translation_direction", [1.0, -1.0]), dtype=float), len(index))
        epsilon = float(settings["translation_fraction"]) * scale[index] * direction
        current[index] += epsilon
        parameters = {"epsilon": epsilon.tolist()}
    elif transform == "scaling":
        factor = float(settings["scale_factor"])
        current[index] *= factor
        parameters = {"lambda": factor}
    else:
        raise ValueError(transform)
    current = _clip(current, stats.part(part_name, "minimum"), stats.part(part_name, "maximum"))
    if isinstance(result, dict):
        shape = np.asarray(result[part_name]).shape
        result[part_name] = current.reshape(shape).astype(np.asarray(result[part_name]).dtype)
    else:
        result = current.reshape(np.asarray(result).shape).astype(np.asarray(result).dtype)
    return result, parameters


def _rotate(point: np.ndarray, center: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.array([[c, -s], [s, c]], dtype=float)
    return center + matrix @ (point - center)


class EnvironmentAdapter:
    name = "base"

    def transform(self, env, source_observation: Any, transform: str,
                  rng: np.random.Generator, settings: dict[str, Any],
                  stats: ObservationStatistics) -> tuple[Any, dict[str, Any]]:
        raise NotImplementedError

    def prepare_as_initial(self, env, observation: Any) -> None:
        current = env
        while True:
            if hasattr(current, "_elapsed_steps"):
                current._elapsed_steps = 0
            if not hasattr(current, "env"):
                break
            current = current.env


class CartPoleAdapter(EnvironmentAdapter):
    name = "CartPole"

    def transform(self, env, source_observation, transform, rng, settings, stats):
        target, parameters = _generic_target(source_observation, "observation", [0, 1, 2, 3],
                                             transform, rng, settings, stats)
        env.unwrapped.state = np.asarray(target, dtype=np.float64).copy()
        env.unwrapped.steps_beyond_terminated = None
        self.prepare_as_initial(env, target)
        return target, parameters


class LunarLanderAdapter(EnvironmentAdapter):
    name = "LunarLander"
    viewport_w, viewport_h, scale, fps, leg_down = 600.0, 400.0, 30.0, 50.0, 18.0

    def prepare_as_initial(self, env, observation: Any) -> None:
        # A recorded terminal observation may be selected as a new source state.
        # Clear episode-local termination/shaping memory after replay so it is
        # evaluated as an initial state rather than as a continuation of the old
        # episode.
        super().prepare_as_initial(env, observation)
        target = np.asarray(observation, dtype=float)
        u = env.unwrapped
        u.game_over = False
        u.prev_shaping = (-100 * np.hypot(target[0], target[1])
                          -100 * np.hypot(target[2], target[3]) -100 * abs(target[4])
                          +10 * target[6] +10 * target[7])

    def transform(self, env, source_observation, transform, rng, settings, stats):
        target, parameters = _generic_target(source_observation, "observation", list(range(6)),
                                             transform, rng, settings, stats)
        u = env.unwrapped
        old_position = np.array(u.lander.position, dtype=float)
        new_position = np.array([
            float(target[0]) * (self.viewport_w / self.scale / 2) + self.viewport_w / self.scale / 2,
            float(target[1]) * (self.viewport_h / self.scale / 2) + u.helipad_y + self.leg_down / self.scale,
        ])
        new_velocity = np.array([
            float(target[2]) * self.fps / (self.viewport_w / self.scale / 2),
            float(target[3]) * self.fps / (self.viewport_h / self.scale / 2),
        ])
        angle_delta = float(target[4]) - float(u.lander.angle)
        bodies = [u.lander, *u.legs]
        velocity_delta = new_velocity - np.array(u.lander.linearVelocity, dtype=float)
        target_angular_velocity = float(target[5]) * self.fps / 20.0
        angular_velocity_delta = target_angular_velocity - float(u.lander.angularVelocity)
        for body in bodies:
            position = _rotate(np.array(body.position, dtype=float), old_position, angle_delta)
            body.position = tuple(position + (new_position - old_position))
            body.angle = float(body.angle + angle_delta)
            body.linearVelocity = tuple(np.array(body.linearVelocity, dtype=float) + velocity_delta)
            body.angularVelocity = float(body.angularVelocity + angular_velocity_delta)
            body.awake = True
        u.game_over = False
        u.prev_shaping = (-100 * np.hypot(target[0], target[1])
                          -100 * np.hypot(target[2], target[3]) -100 * abs(target[4])
                          +10 * target[6] +10 * target[7])
        self.prepare_as_initial(env, target)
        return np.asarray(target, dtype=np.float32), parameters


class BipedalWalkerAdapter(EnvironmentAdapter):
    name = "BipedalWalker"

    def prepare_as_initial(self, env, observation: Any) -> None:
        super().prepare_as_initial(env, observation)
        env.unwrapped.game_over = False
    fps, scale, viewport_w, viewport_h = 50.0, 30.0, 600.0, 400.0

    def transform(self, env, source_observation, transform, rng, settings, stats):
        # Only the physically controllable hull components of the 24-D observation
        # are transformed. Joint contacts and lidar values remain environment-derived.
        target, parameters = _generic_target(source_observation, "observation", [0, 1, 2, 3],
                                             transform, rng, settings, stats)
        u = env.unwrapped
        center = np.array(u.hull.position, dtype=float)
        angle_delta = float(target[0]) - float(u.hull.angle)
        new_velocity = np.array([
            float(target[2]) / (0.3 * (self.viewport_w / self.scale) / self.fps),
            float(target[3]) / (0.3 * (self.viewport_h / self.scale) / self.fps),
        ])
        velocity_delta = new_velocity - np.array(u.hull.linearVelocity, dtype=float)
        new_angular = float(target[1]) * self.fps / 2.0
        angular_delta = new_angular - float(u.hull.angularVelocity)
        for body in [u.hull, *u.legs]:
            body.position = tuple(_rotate(np.array(body.position, dtype=float), center, angle_delta))
            body.angle = float(body.angle + angle_delta)
            body.linearVelocity = tuple(np.array(body.linearVelocity, dtype=float) + velocity_delta)
            body.angularVelocity = float(body.angularVelocity + angular_delta)
            body.awake = True
        u.game_over = False
        u.prev_shaping = 130.0 * float(u.hull.position[0]) / self.scale - 5.0 * abs(float(target[0]))
        self.prepare_as_initial(env, target)
        return np.asarray(target, dtype=np.float32), parameters


class HalfCheetahAdapter(EnvironmentAdapter):
    name = "HalfCheetah"

    def transform(self, env, source_observation, transform, rng, settings, stats):
        target, parameters = _generic_target(source_observation, "observation",
                                             list(range(len(source_observation))),
                                             transform, rng, settings, stats)
        u = env.unwrapped
        qpos = np.array(u.data.qpos, copy=True)
        qvel = np.array(u.data.qvel, copy=True)
        qpos[1:] = np.asarray(target[:len(qpos) - 1], dtype=float)
        qvel[:] = np.asarray(target[len(qpos) - 1:], dtype=float)
        u.set_state(qpos, qvel)
        observation = np.asarray(u._get_obs(), dtype=np.float32)
        self.prepare_as_initial(env, observation)
        return observation, parameters


class FetchReachAdapter(EnvironmentAdapter):
    name = "FetchReachDense"

    def transform(self, env, source_observation, transform, rng, settings, stats):
        target, parameters = _generic_target(source_observation, "desired_goal", [0, 1, 2],
                                             transform, rng, settings, stats)
        u = env.unwrapped
        u.goal = np.asarray(target["desired_goal"], dtype=np.float64).copy()
        observation = u._get_obs()
        self.prepare_as_initial(env, observation)
        return observation, parameters


class ParkingAdapter(EnvironmentAdapter):
    name = "Highway-Parking"

    def prepare_as_initial(self, env, observation: Any) -> None:
        super().prepare_as_initial(env, observation)
        vehicle = getattr(env.unwrapped, "vehicle", None)
        if vehicle is not None:
            vehicle.crashed = False

    def transform(self, env, source_observation, transform, rng, settings, stats):
        u = env.unwrapped
        vehicle = u.controlled_vehicles[0]
        achieved = np.asarray(source_observation["achieved_goal"], dtype=float)
        scale = np.maximum(stats.part("achieved_goal", "q99") - stats.part("achieved_goal", "q01"), 1e-6)
        pose = np.array([vehicle.position[0], vehicle.position[1], vehicle.speed, vehicle.heading], dtype=float)
        if transform == "perturbation":
            delta = np.array([
                rng.normal(0, settings["perturbation_fraction"] * scale[0]),
                rng.normal(0, settings["perturbation_fraction"] * scale[1]),
                rng.normal(0, settings["perturbation_fraction"] * max(scale[2], scale[3])),
                rng.normal(0, settings["perturbation_fraction"] * 0.25),
            ])
            pose += delta
            parameters = {"delta_semantic_xy_speed_heading": delta.tolist()}
        elif transform == "translation":
            epsilon = np.array([
                settings["translation_fraction"] * scale[0],
                -settings["translation_fraction"] * scale[1], 0.0, 0.0,
            ])
            pose += epsilon
            parameters = {"epsilon_semantic_xy_speed_heading": epsilon.tolist()}
        elif transform == "scaling":
            factor = float(settings["scale_factor"])
            goal = np.asarray(vehicle.goal.position, dtype=float)
            pose[:2] = goal + factor * (pose[:2] - goal)
            pose[2] *= factor
            parameters = {"lambda": factor, "scaling_origin": "parking_goal"}
        else:
            raise ValueError(transform)
        low = stats.part("achieved_goal", "minimum")
        high = stats.part("achieved_goal", "maximum")
        pose[0] = float(np.clip(pose[0], low[0], high[0]))
        pose[1] = float(np.clip(pose[1], low[1], high[1]))
        vehicle.position = np.asarray(pose[:2], dtype=float)
        vehicle.speed = float(pose[2])
        vehicle.heading = float((pose[3] + np.pi) % (2 * np.pi) - np.pi)
        vehicle.crashed = False
        u.time = 0
        observation = u.observation_type.observe()
        self.prepare_as_initial(env, observation)
        return observation, parameters


def adapter_for(environment_name: str) -> EnvironmentAdapter:
    mapping = {
        "CartPole": CartPoleAdapter,
        "LunarLander": LunarLanderAdapter,
        "BipedalWalker": BipedalWalkerAdapter,
        "HalfCheetah": HalfCheetahAdapter,
        "FetchReachDense": FetchReachAdapter,
        "Highway-Parking": ParkingAdapter,
    }
    try:
        return mapping[environment_name]()
    except KeyError as error:
        raise ValueError(f"Unsupported environment adapter: {environment_name}") from error
