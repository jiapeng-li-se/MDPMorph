"""A small, evaluation-budgeted, population-based genetic search baseline.

The environment-specific adapter must reuse the SA-TCG implementation for:
state restoration/repair, MR input transformation, agent execution, MR output
distance, threshold comparison, and trajectory diversity. This module only
changes the search strategy.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .resource_monitor import ResourceMonitor


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 20
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.8
    mutation_probability: float | None = None
    mutation_sigma_fraction: float = 0.05
    evaluation_budget: int = 1000
    seed: int = 0

    def validate(self, dimension: int) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least two")
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be in [1, population_size)")
        if not 2 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be in [2, population_size]")
        if not 0.0 <= self.crossover_probability <= 1.0:
            raise ValueError("crossover_probability must be in [0, 1]")
        probability = self.mutation_probability
        if probability is not None and not 0.0 <= probability <= 1.0:
            raise ValueError("mutation_probability must be in [0, 1]")
        if self.mutation_sigma_fraction < 0.0:
            raise ValueError("mutation_sigma_fraction must be non-negative")
        if self.evaluation_budget < self.population_size:
            raise ValueError("evaluation_budget must cover the initial population")
        if dimension < 1:
            raise ValueError("the genome must contain at least one dimension")


@dataclass(frozen=True)
class Evaluation:
    """One call to the common SA-TCG/MR evaluator.

    Energy follows SA-TCG's minimization convention. The adapter, rather than
    the GA, computes the same divergence/diversity objective form. The GA uses
    its own predefined weight schedule, while the MR violation event and
    candidate-evaluation budget remain identical across methods.
    """

    energy: float
    mr_distance: float
    violated: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    found: bool
    genome: np.ndarray | None
    evaluation: Evaluation | None
    evaluations: int
    generations: int
    first_failure_evaluation: int | None
    history: list[dict[str, Any]]
    resource_usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        evaluation = None
        if self.evaluation is not None:
            evaluation = {
                "energy": float(self.evaluation.energy),
                "mr_distance": float(self.evaluation.mr_distance),
                "violated": bool(self.evaluation.violated),
                "metadata": self.evaluation.metadata,
            }
        return {
            "method": "SimpleGA",
            "found": bool(self.found),
            "genome": self.genome.tolist() if self.genome is not None else None,
            "evaluation": evaluation,
            "evaluations": int(self.evaluations),
            "generations": int(self.generations),
            "first_failure_evaluation": self.first_failure_evaluation,
            "history": self.history,
            "resource_usage": self.resource_usage,
        }

    def write_json(self, path: Path) -> None:
        """Atomically persist the search trace and final resource record."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")

        def convert(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(f"Cannot serialize {type(value).__name__}")

        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False,
                       default=convert),
            encoding="utf-8",
        )
        os.replace(temporary, path)


Evaluator = Callable[[np.ndarray, np.ndarray, float], Evaluation]
Repair = Callable[[np.ndarray], np.ndarray]


def _tournament(energies: np.ndarray, size: int,
                rng: np.random.Generator) -> int:
    competitors = rng.choice(len(energies), size=size, replace=False)
    return int(competitors[np.argmin(energies[competitors])])


def _offspring(left: np.ndarray, right: np.ndarray, low: np.ndarray,
               high: np.ndarray, config: GAConfig,
               rng: np.random.Generator) -> np.ndarray:
    if rng.random() < config.crossover_probability:
        # Arithmetic crossover avoids a representation-specific bit encoding.
        mixing = rng.random(left.shape)
        child = mixing * left + (1.0 - mixing) * right
    else:
        child = np.array(left, copy=True)
    probability = (1.0 / len(child) if config.mutation_probability is None
                   else config.mutation_probability)
    mutated = rng.random(child.shape) < probability
    if np.any(mutated):
        scale = np.maximum(high - low, 1e-12)
        child[mutated] += rng.normal(
            0.0, config.mutation_sigma_fraction * scale[mutated])
    return np.clip(child, low, high)


def simple_ga_search(initial_population: np.ndarray, low: np.ndarray,
                     high: np.ndarray, evaluator: Evaluator,
                     config: GAConfig = GAConfig(),
                     repair: Repair | None = None,
                     workload_provider: Callable[[], dict[str, Any]] | None = None
                     ) -> SearchResult:
    """Run SimpleGA with an exact count of expensive candidate evaluations.

    ``evaluator(candidate, reference_parent, progress)`` must execute the
    source/follow-up pair and return the same scalar energy and violation event
    used by SA-TCG. ``progress`` is in [0, 1] and permits the adapter to apply
    the pre-registered SA-TCG weight schedule at the equivalent budget point.
    A repair callback may project offspring to a valid/replayable DRL state.
    """

    population = np.asarray(initial_population, dtype=np.float64)
    if population.ndim != 2:
        raise ValueError("initial_population must be a 2-D array")
    low = np.asarray(low, dtype=np.float64).reshape(-1)
    high = np.asarray(high, dtype=np.float64).reshape(-1)
    if population.shape != (config.population_size, len(low)):
        raise ValueError("initial_population shape does not match the GA config")
    if high.shape != low.shape or np.any(high < low):
        raise ValueError("invalid lower/upper bounds")
    config.validate(population.shape[1])
    population = np.clip(population, low, high)
    rng = np.random.default_rng(config.seed)
    evaluations = 0
    generation = 0
    history: list[dict[str, Any]] = []
    monitor = ResourceMonitor(workload_provider=workload_provider).start()

    def finish(found: bool, genome: np.ndarray | None,
               result: Evaluation | None, first_failure: int | None
               ) -> SearchResult:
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
        return SearchResult(found, genome, result, evaluations, generation,
                            first_failure, history, resources)

    def assess(candidate: np.ndarray, reference: np.ndarray) -> Evaluation:
        nonlocal evaluations
        progress = evaluations / max(config.evaluation_budget - 1, 1)
        result = evaluator(candidate, reference, progress)
        evaluations += 1
        if not np.isfinite(result.energy) or not np.isfinite(result.mr_distance):
            raise ValueError("the evaluator returned a non-finite result")
        history.append({
            "evaluation": evaluations,
            "generation": generation,
            "energy": float(result.energy),
            "mr_distance": float(result.mr_distance),
            "violated": bool(result.violated),
            "resource_snapshot": monitor.snapshot(),
        })
        return result
    try:
        scores: list[Evaluation] = []
        for individual in population:
            result = assess(individual, individual)
            scores.append(result)
            if result.violated:
                return finish(True, individual.copy(), result, evaluations)

        while evaluations < config.evaluation_budget:
            generation += 1
            energies = np.asarray([result.energy for result in scores])
            elite_indices = np.argsort(energies)[:config.elite_count]
            next_population = [population[index].copy() for index in elite_indices]
            next_scores = [scores[index] for index in elite_indices]
            while (len(next_population) < config.population_size
                   and evaluations < config.evaluation_budget):
                left_index = _tournament(energies, config.tournament_size, rng)
                right_index = _tournament(energies, config.tournament_size, rng)
                child = _offspring(population[left_index], population[right_index],
                                   low, high, config, rng)
                if repair is not None:
                    child = np.asarray(repair(child), dtype=np.float64)
                    if child.shape != low.shape:
                        raise ValueError("repair returned an incompatible state")
                    child = np.clip(child, low, high)
                result = assess(child, population[left_index])
                if result.violated:
                    return finish(True, child.copy(), result, evaluations)
                next_population.append(child)
                next_scores.append(result)
            # A partial final generation need not be evolved because the budget is
            # exhausted; retaining it keeps the reported evaluation count exact.
            if len(next_population) < config.population_size:
                break
            population = np.asarray(next_population)
            scores = next_scores

        best = int(np.argmin([result.energy for result in scores]))
        return finish(False, population[best].copy(), scores[best], None)
    finally:
        monitor.stop()
