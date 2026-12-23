"""End-to-end SimpleGA adapter using the same archive and MR objective as SA-TCG."""

from __future__ import annotations

import argparse
import json
import time
import os
from pathlib import Path
from typing import Any

import numpy as np

from mdpmorph_mrs.core import flatten_observation
from mdpmorph_mrs.runner import file_sha256

from .mr_evaluator import MRCandidateEvaluator
from .sa_runner import _json_default, _trajectory_diversity
from .sa_tcg import objective_weights
from .simple_ga import Evaluation, GAConfig, simple_ga_search


def run(config_path: Path, rules_path: Path, model_path: Path,
        policy_kind: str, relation: str, seed: int, budget: int,
        output: Path, source_cases_path: Path | None = None,
        split: str = "evaluation",
        population_size: int = 20, elite_count: int = 2,
        tournament_size: int = 3, crossover_probability: float = 0.8,
        mutation_sigma_fraction: float = 0.05,
        diversity_steps: int = 10,
        shared_evaluator: MRCandidateEvaluator | None = None) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite SimpleGA output: {output}")
    output.mkdir(parents=True)
    mr = (shared_evaluator if shared_evaluator is not None else
          MRCandidateEvaluator(config_path, rules_path, model_path,
                               policy_kind, source_cases_path))
    mr.reset_counters()
    cases = mr.cases(split)
    if len(cases) < population_size:
        raise ValueError(
            f"SimpleGA needs at least {population_size} {split} cases; "
            f"found {len(cases)}")
    features = np.stack([
        flatten_observation(case["stored_observation"]) for case in cases
    ]).astype(np.float64)
    features /= np.maximum(mr.state_scale.reshape(1, -1), 1e-6)
    low, high = features.min(axis=0), features.max(axis=0)
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(cases), size=population_size, replace=False)
    population = features[selected].copy()
    trajectories: dict[int, np.ndarray] = {}
    threshold = float(mr.rules[relation]["pair_threshold"])
    threshold_scale = max(abs(threshold), 1e-8)

    def nearest(genome: np.ndarray) -> int:
        return int(np.argmin(np.mean(np.square(features - genome), axis=1)))

    def repair(genome: np.ndarray) -> np.ndarray:
        return features[nearest(genome)].copy()

    def evaluate(genome: np.ndarray, parent: np.ndarray,
                 progress: float) -> Evaluation:
        index, parent_index = nearest(genome), nearest(parent)
        raw = mr.evaluate(cases[index], relation,
                          include_source_trajectory=True,
                          source_trajectory_steps=max(1, diversity_steps - 1))
        trajectory = np.asarray(raw.metadata.pop("_source_trajectory"))
        parent_trajectory = trajectories.get(parent_index, trajectory)
        diversity = _trajectory_diversity(
            parent_trajectory, trajectory, diversity_steps)
        trajectories[index] = trajectory
        score = float(raw.raw_score) if raw.raw_score is not None else 0.0
        divergence = -score / threshold_scale
        temperature_ratio = 0.01 ** float(np.clip(progress, 0.0, 1.0))
        w1, w2 = objective_weights(temperature_ratio, 1.0)
        metadata = {"case_id": cases[index]["case_id"],
                    "case_index": int(cases[index]["index"]),
                    "threshold": threshold, **raw.metadata}
        return Evaluation(w1 * divergence + w2 * (-diversity), score,
                          raw.violated, metadata)

    config = GAConfig(population_size, elite_count, tournament_size,
                      crossover_probability, None, mutation_sigma_fraction,
                      budget, seed)
    started = time.perf_counter()
    result = simple_ga_search(
        population, low, high, evaluate, config, repair,
        workload_provider=mr.resource_counters)
    elapsed = time.perf_counter() - started
    payload = result.to_dict()
    successful_index = (result.evaluation.metadata.get("case_index")
                        if result.found and result.evaluation else None)
    payload.update({
        "protocol": (
            "SimpleGA with the common MR violation criterion, the same "
            "two-term objective form, and an exact candidate-pair budget"),
        "environment": mr.config["name"], "relation": relation,
        "seed": seed, "budget_candidate_pairs": budget,
        "case_split": split,
        "candidate_pool_size": len(cases),
        "NETP_contribution": int(result.found),
        "TFF_seconds": elapsed if result.found else None,
        "IFF_candidate_pairs": result.evaluations if result.found else None,
        "executed_candidate_pairs": result.evaluations,
        "successful_case_index": successful_index,
        "successful_case_id": (result.evaluation.metadata.get("case_id")
                               if result.found and result.evaluation else None),
        "successful_raw_score": (result.evaluation.mr_distance
                                 if result.found and result.evaluation else None),
        "pair_threshold": threshold,
        "model": mr.policy_metadata,
        "mr_config": str(config_path.resolve()),
        "mr_config_sha256": file_sha256(config_path.resolve()),
        "rules": str(rules_path.resolve()),
        "rules_sha256": file_sha256(rules_path.resolve()),
        "source_cases": str(mr.archive_path),
        "source_cases_sha256": file_sha256(mr.archive_path),
        "elapsed_seconds": elapsed,
    })
    target = output / "result.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                    default=_json_default), encoding="utf-8")
    os.replace(temporary, target)
    print(json.dumps({"environment": payload["environment"],
                      "relation": relation, "seed": seed,
                      "found": result.found, "TFF": payload["TFF_seconds"],
                      "IFF": payload["IFF_candidate_pairs"],
                      "output": str(output)}, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SimpleGA MR search")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy-kind", default="auto")
    parser.add_argument("--relation", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--split", choices=["evaluation"], default="evaluation")
    parser.add_argument("--source-cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument("--crossover-probability", type=float, default=0.8)
    parser.add_argument("--mutation-sigma-fraction", type=float, default=0.05)
    parser.add_argument("--diversity-steps", type=int, default=10)
    args = parser.parse_args()
    run(args.config.resolve(), args.rules.resolve(), args.model.resolve(),
        args.policy_kind, args.relation.upper(), args.seed, args.budget,
        args.output.resolve(),
        args.source_cases.resolve() if args.source_cases else None,
        args.split,
        args.population_size, args.elite_count, args.tournament_size,
        args.crossover_probability, args.mutation_sigma_fraction,
        args.diversity_steps)


if __name__ == "__main__":
    main()
