"""Command-line adapter joining SA-TCG to the shared DRL MR evaluator."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from mdpmorph_mrs.core import flatten_observation
from mdpmorph_mrs.runner import file_sha256

from .mr_evaluator import MRCandidateEvaluator
from .sa_tcg import Evaluation, SAConfig, sa_tcg_search


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _trajectory_diversity(left: np.ndarray, right: np.ndarray,
                          maximum_states: int) -> float:
    length = min(len(left), len(right), maximum_states)
    if length < 1:
        return 0.0
    difference = np.asarray(left[:length]) - np.asarray(right[:length])
    # RMSE is normalized by state dimension and then averaged over the first k
    # states, matching the normalized Euclidean trajectory term in the paper.
    return float(np.mean(np.sqrt(np.mean(np.square(difference), axis=1))))


class ArchiveNeighborhood:
    """Replay-safe NeighborSampling over states encountered during training."""

    def __init__(self, features: np.ndarray, sample_size: int,
                 start_radius_fraction: float, end_radius_fraction: float,
                 global_jump_probability: float,
                 avoid_revisits: bool = False):
        self.features = np.asarray(features, dtype=np.float64)
        self.sample_size = max(2, int(sample_size))
        self.start_radius_fraction = float(start_radius_fraction)
        self.end_radius_fraction = float(end_radius_fraction)
        self.global_jump_probability = float(global_jump_probability)
        self.avoid_revisits = bool(avoid_revisits)
        self.visited: set[int] = set()
        if len(self.features) < 2:
            raise ValueError("SA-TCG requires at least two source states")
        if not 0.0 <= self.global_jump_probability <= 1.0:
            raise ValueError("global_jump_probability must be in [0,1]")
        # Calibrate the radius from the candidate archive itself. This removes
        # environment-specific units without using mutant evaluation outcomes.
        calibration = self.features[:min(512, len(self.features))]
        anchor = np.median(calibration, axis=0)
        distances = np.sqrt(np.mean(np.square(calibration - anchor), axis=1))
        self.archive_radius = max(float(np.median(distances)), 1e-6)

    def mark_visited(self, candidate: int) -> None:
        self.visited.add(int(candidate))

    def _available(self, current: int) -> np.ndarray:
        candidates = np.arange(len(self.features), dtype=np.int64)
        mask = candidates != int(current)
        if self.avoid_revisits and len(self.visited) < len(self.features) - 1:
            mask &= ~np.isin(candidates, np.fromiter(
                self.visited, dtype=np.int64, count=len(self.visited)))
        return candidates[mask]

    def __call__(self, current: int, progress: float,
                 rng: np.random.Generator) -> int:
        available = self._available(current)
        if len(available) == 0:
            available = np.delete(np.arange(len(self.features)), current)
        count = min(self.sample_size, len(available))
        if rng.random() < self.global_jump_probability:
            value = int(rng.choice(available))
            self.mark_visited(value)
            return value
        # Draw a cheap random neighborhood and select the state whose distance
        # is closest to the cooling-dependent perturbation radius.
        choices = rng.choice(available, size=count, replace=False)
        distances = np.sqrt(np.mean(np.square(
            self.features[choices] - self.features[current]), axis=1))
        fraction = (self.start_radius_fraction
                    * (self.end_radius_fraction
                       / max(self.start_radius_fraction, 1e-12)) ** progress)
        target = self.archive_radius * fraction
        value = int(choices[int(np.argmin(np.abs(distances - target)))])
        self.mark_visited(value)
        return value


def run(config_path: Path, rules_path: Path, model_path: Path,
        policy_kind: str, relation: str, seed: int, budget: int,
        output: Path, split: str = "evaluation",
        source_cases_path: Path | None = None,
        initial_temperature: float = 1.0, minimum_temperature: float = 0.01,
        inner_loop: int = 10, cooling_rate: float | None = None,
        neighbor_sample_size: int = 128,
        start_radius_fraction: float = 0.50,
        end_radius_fraction: float = 0.05,
        global_jump_probability: float = 0.08,
        diversity_steps: int = 10,
        avoid_revisits: bool = False,
        diversity_weight_initial: float = 0.5,
        diversity_weight_final: float = 0.0,
        ablate_diversity: bool = False,
        shared_evaluator: MRCandidateEvaluator | None = None) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite SA-TCG output: {output}")
    output.mkdir(parents=True)
    mr = (shared_evaluator if shared_evaluator is not None else
          MRCandidateEvaluator(config_path, rules_path, model_path,
                               policy_kind, source_cases_path))
    mr.reset_counters()
    cases = mr.cases(split)
    if len(cases) < 2:
        raise ValueError(f"At least two {split} source states are required")
    features = np.stack([
        flatten_observation(case["stored_observation"]) for case in cases
    ]).astype(np.float64)
    features = features / np.maximum(mr.state_scale.reshape(1, -1), 1e-6)
    neighborhood = ArchiveNeighborhood(
        features, neighbor_sample_size, start_radius_fraction,
        end_radius_fraction, global_jump_probability, avoid_revisits)
    rng = np.random.default_rng(seed)
    initial = int(rng.integers(len(cases)))
    neighborhood.mark_visited(initial)
    trajectories: dict[int, np.ndarray] = {}
    threshold = float(mr.rules[relation]["pair_threshold"])
    threshold_scale = max(abs(threshold), 1e-8)

    def evaluate(candidate: int, reference: int,
                 divergence_weight: float, diversity_weight: float
                 ) -> Evaluation:
        use_diversity = not ablate_diversity
        raw = mr.evaluate(cases[candidate], relation,
                          include_source_trajectory=use_diversity,
                          source_trajectory_steps=(max(1, diversity_steps - 1)
                                                   if use_diversity else None))
        if use_diversity:
            trajectory = np.asarray(raw.metadata.pop("_source_trajectory"))
            reference_trajectory = trajectories.get(reference, trajectory)
            diversity = _trajectory_diversity(
                reference_trajectory, trajectory, diversity_steps)
            trajectories[candidate] = trajectory
        else:
            diversity = 0.0
        score = float(raw.raw_score) if raw.raw_score is not None else 0.0
        divergence = -score / threshold_scale
        diversity_term = -diversity
        energy = (divergence_weight * divergence
                  + diversity_weight * diversity_term)
        metadata = {
            "case_id": cases[candidate]["case_id"],
            "case_index": int(cases[candidate]["index"]),
            "suite_id": int(cases[candidate]["suite_id"]),
            "threshold": threshold,
            **raw.metadata,
        }
        return Evaluation(energy, score, raw.violated, divergence,
                          diversity_term, raw.applicable, metadata)

    if ablate_diversity:
        diversity_weight_initial = diversity_weight_final = 0.0
    config = SAConfig(initial_temperature, minimum_temperature, inner_loop,
                      cooling_rate, budget, seed,
                      diversity_weight_initial, diversity_weight_final)
    started = time.perf_counter()
    result = sa_tcg_search(initial, evaluate, neighborhood, config,
                           workload_provider=mr.resource_counters)
    elapsed = time.perf_counter() - started
    payload = result.to_dict()
    payload.update({
        "method": "SA-TCG*" if ablate_diversity else "SA-TCG",
        "protocol": ("SA-TCG divergence-only ablation with identical neighborhood "
                     "and cooling" if ablate_diversity else
                     "paper-faithful SA-TCG with archive-constrained neighbors"),
        "diversity_objective_enabled": not ablate_diversity,
        "environment": mr.config["name"],
        "relation": relation,
        "seed": int(seed),
        "budget_candidate_pairs": int(budget),
        "candidate_pool_size": len(cases),
        "NETP_contribution": int(result.found),
        "TFF_seconds": elapsed if result.found else None,
        "IFF_candidate_pairs": result.evaluations if result.found else None,
        "executed_candidate_pairs": result.evaluations,
        "successful_case_id": (result.evaluation.metadata.get("case_id")
                               if result.found else None),
        "successful_case_index": (result.evaluation.metadata.get("case_index")
                                  if result.found else None),
        "successful_raw_score": (result.evaluation.mr_distance
                                 if result.found else None),
        "pair_threshold": threshold,
        "comparison": "violation iff raw_score >= pair_threshold",
        "neighbor_sampling": {
            "candidate_subset_size": neighbor_sample_size,
            "start_radius_fraction": start_radius_fraction,
            "end_radius_fraction": end_radius_fraction,
            "global_jump_probability": global_jump_probability,
            "avoid_revisits": avoid_revisits,
            "diversity_weight_initial": diversity_weight_initial,
            "diversity_weight_final": diversity_weight_final,
            "archive_radius": neighborhood.archive_radius,
            "diversity_states_k": diversity_steps,
        },
        "model": mr.policy_metadata,
        "mr_config": str(config_path.resolve()),
        "mr_config_sha256": file_sha256(config_path.resolve()),
        "rules": str(rules_path.resolve()),
        "rules_sha256": file_sha256(rules_path.resolve()),
        "source_cases": str(mr.archive_path),
        "source_cases_sha256": file_sha256(mr.archive_path),
        "elapsed_seconds": elapsed,
    })
    result_path = output / "result.json"
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                    default=_json_default),
                         encoding="utf-8")
    temporary.replace(result_path)
    print(json.dumps({
        "environment": payload["environment"], "relation": relation,
        "seed": seed, "found": result.found,
        "TFF": payload["TFF_seconds"], "IFF": payload["IFF_candidate_pairs"],
        "output": str(output),
    }, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SA-TCG under an exact candidate-pair budget")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy-kind", choices=["auto", "sb3", "model_mutant"],
                        default="auto")
    parser.add_argument("--relation", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--split", choices=["threshold_train", "evaluation", "all"],
                        default="evaluation")
    parser.add_argument("--source-cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-temperature", type=float, default=1.0)
    parser.add_argument("--minimum-temperature", type=float, default=0.01)
    parser.add_argument("--inner-loop", type=int, default=10)
    parser.add_argument("--cooling-rate", type=float)
    parser.add_argument("--neighbor-sample-size", type=int, default=128)
    parser.add_argument("--start-radius-fraction", type=float, default=0.50)
    parser.add_argument("--end-radius-fraction", type=float, default=0.05)
    parser.add_argument("--global-jump-probability", type=float, default=0.08)
    parser.add_argument("--diversity-steps", type=int, default=10)
    parser.add_argument("--avoid-revisits", action="store_true")
    parser.add_argument("--diversity-weight-initial", type=float, default=0.5)
    parser.add_argument("--diversity-weight-final", type=float, default=0.0)
    parser.add_argument("--ablate-diversity", action="store_true")
    args = parser.parse_args()
    run(args.config.resolve(), args.rules.resolve(), args.model.resolve(),
        args.policy_kind, args.relation.upper(), args.seed, args.budget,
        args.output.resolve(), args.split,
        args.source_cases.resolve() if args.source_cases else None,
        args.initial_temperature, args.minimum_temperature, args.inner_loop,
        args.cooling_rate, args.neighbor_sample_size,
        args.start_radius_fraction, args.end_radius_fraction,
        args.global_jump_probability, args.diversity_steps,
        args.avoid_revisits, args.diversity_weight_initial,
        args.diversity_weight_final, args.ablate_diversity)


if __name__ == "__main__":
    main()
