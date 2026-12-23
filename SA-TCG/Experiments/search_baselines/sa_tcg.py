"""Evaluation-budgeted implementation of the paper's SA-TCG algorithm.

One evaluation means executing one source/follow-up test pair.  This is the
same expensive unit used by the Random and SimpleGA baselines, so an equal
``evaluation_budget`` gives the three methods the same search budget.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .resource_monitor import ResourceMonitor


@dataclass(frozen=True)
class SAConfig:
    initial_temperature: float = 1.0
    minimum_temperature: float = 0.01
    inner_loop: int = 10
    cooling_rate: float | None = None
    evaluation_budget: int = 1000
    seed: int = 0
    diversity_weight_initial: float = 0.5
    diversity_weight_final: float = 0.0

    def validate(self) -> None:
        if self.initial_temperature <= 0.0:
            raise ValueError("initial_temperature must be positive")
        if not 0.0 < self.minimum_temperature < self.initial_temperature:
            raise ValueError("minimum_temperature must be between zero and T0")
        if self.inner_loop < 1 or self.evaluation_budget < 1:
            raise ValueError("inner_loop and evaluation_budget must be positive")
        if self.cooling_rate is not None and not 0.0 < self.cooling_rate < 1.0:
            raise ValueError("cooling_rate must be in (0, 1)")
        if not 0.0 <= self.diversity_weight_final <= 1.0:
            raise ValueError("diversity_weight_final must be in [0, 1]")
        if not 0.0 <= self.diversity_weight_initial <= 1.0:
            raise ValueError("diversity_weight_initial must be in [0, 1]")

    def effective_cooling_rate(self) -> float:
        """Choose alpha so the temperature schedule spans the full budget."""
        if self.cooling_rate is not None:
            return self.cooling_rate
        levels = max(1, math.ceil(max(self.evaluation_budget - 1, 1)
                                  / self.inner_loop))
        return float((self.minimum_temperature / self.initial_temperature)
                     ** (1.0 / levels))


@dataclass(frozen=True)
class Evaluation:
    energy: float
    mr_distance: float
    violated: bool
    divergence: float
    diversity: float
    applicable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    found: bool
    candidate: int
    evaluation: Evaluation
    evaluations: int
    accepted_moves: int
    first_failure_evaluation: int | None
    history: list[dict[str, Any]]
    parameters: dict[str, Any]
    resource_usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "SA-TCG",
            "found": bool(self.found),
            "candidate_index": int(self.candidate),
            "evaluation": {
                "energy": float(self.evaluation.energy),
                "mr_distance": float(self.evaluation.mr_distance),
                "violated": bool(self.evaluation.violated),
                "divergence": float(self.evaluation.divergence),
                "diversity": float(self.evaluation.diversity),
                "applicable": bool(self.evaluation.applicable),
                "metadata": self.evaluation.metadata,
            },
            "evaluations": int(self.evaluations),
            "accepted_moves": int(self.accepted_moves),
            "first_failure_evaluation": self.first_failure_evaluation,
            "parameters": self.parameters,
            "history": self.history,
            "resource_usage": self.resource_usage,
        }

    def write_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        def convert(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(f"Cannot serialize {type(value).__name__}")

        temporary.write_text(json.dumps(self.to_dict(), indent=2,
                                        ensure_ascii=False, default=convert),
                             encoding="utf-8")
        os.replace(temporary, path)


Evaluator = Callable[[int, int, float, float], Evaluation]
NeighborSampler = Callable[[int, float, np.random.Generator], int]


def objective_weights(temperature: float, initial_temperature: float,
                      diversity_weight_initial: float = 0.5,
                      diversity_weight_final: float = 0.0
                      ) -> tuple[float, float]:
    """Profile-specific dynamic weights: diversity early, divergence later."""
    ratio = float(np.clip(temperature / initial_temperature, 0.0, 1.0))
    diversity_weight = (diversity_weight_final
                        + (diversity_weight_initial - diversity_weight_final)
                        * ratio)
    return 1.0 - diversity_weight, diversity_weight


def sa_tcg_search(initial_candidate: int, evaluator: Evaluator,
                  neighbor_sampler: NeighborSampler,
                  config: SAConfig = SAConfig(),
                  workload_provider: Callable[[], dict[str, Any]] | None = None
                  ) -> SearchResult:
    """Search for the first MR-violating pair using paper-faithful SA.

    The current candidate is evaluated once. Each neighbor then consumes one
    additional unit of the exact candidate-pair budget. The acceptance rule is
    ``delta < 0 or U(0,1) < exp(-delta/T)`` and geometric cooling occurs after
    every ``inner_loop`` neighbors.
    """
    config.validate()
    rng = np.random.default_rng(config.seed)
    alpha = config.effective_cooling_rate()
    temperature = config.initial_temperature
    evaluations = 0
    accepted = 0
    history: list[dict[str, Any]] = []
    monitor = ResourceMonitor(workload_provider=workload_provider).start()

    def assess(candidate: int, reference: int) -> Evaluation:
        nonlocal evaluations
        w1, w2 = objective_weights(
            temperature, config.initial_temperature,
            config.diversity_weight_initial, config.diversity_weight_final)
        value = evaluator(candidate, reference, w1, w2)
        evaluations += 1
        if not np.isfinite(value.energy) or not np.isfinite(value.mr_distance):
            raise ValueError("the evaluator returned a non-finite result")
        return value

    def record(candidate: int, value: Evaluation, accepted_move: bool,
               delta: float | None) -> None:
        w1, w2 = objective_weights(
            temperature, config.initial_temperature,
            config.diversity_weight_initial, config.diversity_weight_final)
        history.append({
            "evaluation": evaluations,
            "candidate_index": int(candidate),
            "temperature": float(temperature),
            "divergence_weight": w1,
            "diversity_weight": w2,
            "energy": float(value.energy),
            "divergence": float(value.divergence),
            "diversity": float(value.diversity),
            "mr_distance": float(value.mr_distance),
            "applicable": bool(value.applicable),
            "violated": bool(value.violated),
            "accepted": bool(accepted_move),
            "delta_energy": None if delta is None else float(delta),
            "resource_snapshot": monitor.snapshot(),
        })

    def finish(found: bool, candidate: int, value: Evaluation) -> SearchResult:
        resources = monitor.stop()
        workload = dict(resources.get("workload", {}))
        workload["candidate_pairs"] = evaluations
        resources["workload"] = workload
        resources["normalized_resource_cost"] = {
            "effective_pairs": int(found),
            "cpu_seconds_per_effective_pair": (
                float(resources["process_cpu_seconds"]) if found else None),
            "rollouts_per_effective_pair": (
                workload.get("agent_environment_rollouts") if found else None),
            "environment_steps_per_effective_pair": (
                workload.get("total_environment_steps") if found else None),
        }
        parameters = {
            "initial_temperature": config.initial_temperature,
            "minimum_temperature": config.minimum_temperature,
            "inner_loop": config.inner_loop,
            "cooling_rate": alpha,
            "evaluation_budget": config.evaluation_budget,
            "seed": config.seed,
            "diversity_weight_initial": config.diversity_weight_initial,
            "diversity_weight_final": config.diversity_weight_final,
        }
        return SearchResult(found, candidate, value, evaluations, accepted,
                            evaluations if found else None, history,
                            parameters, resources)

    try:
        current = int(initial_candidate)
        current_value = assess(current, current)
        best_candidate, best_value = current, current_value
        record(current, current_value, True, None)
        if current_value.violated:
            return finish(True, current, current_value)

        while (evaluations < config.evaluation_budget
               and temperature > config.minimum_temperature):
            for _ in range(config.inner_loop):
                if evaluations >= config.evaluation_budget:
                    break
                progress = evaluations / max(config.evaluation_budget - 1, 1)
                neighbor = int(neighbor_sampler(current, progress, rng))
                candidate_value = assess(neighbor, current)
                delta = candidate_value.energy - current_value.energy
                accept = (delta < 0.0 or rng.random()
                          < math.exp(-min(delta / temperature, 700.0)))
                if accept:
                    current, current_value = neighbor, candidate_value
                    accepted += 1
                if (candidate_value.mr_distance > best_value.mr_distance
                        or (candidate_value.mr_distance == best_value.mr_distance
                            and candidate_value.energy < best_value.energy)):
                    best_candidate, best_value = neighbor, candidate_value
                record(neighbor, candidate_value, accept, delta)
                if candidate_value.violated:
                    return finish(True, neighbor, candidate_value)
            temperature *= alpha
        return finish(False, best_candidate, best_value)
    finally:
        monitor.stop()
