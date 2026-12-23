"""Run many searches for one mutant while loading its policy only once."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path
import uuid

from mdpmorph_mrs.runner import read_json

from .mr_evaluator import MRCandidateEvaluator
from .random_search import run as run_random
from .sa_runner import run as run_sa
from .simple_ga_runner import run as run_ga


def execute(manifest_path: Path) -> None:
    manifest = read_json(manifest_path)
    method = str(manifest["method"])
    config = Path(manifest["config"]).resolve()
    rules = Path(manifest["rules"]).resolve()
    model = Path(manifest["model"]).resolve()
    source_cases = Path(manifest["source_cases"]).resolve()
    policy_kind = str(manifest["policy_kind"])
    budget = int(manifest["budget"])
    case_split = str(manifest.get("case_split", "evaluation"))
    parameters = dict(manifest.get("parameters", {}))
    loaded_at = time.perf_counter()
    evaluator = MRCandidateEvaluator(
        config, rules, model, policy_kind, source_cases)
    load_seconds = time.perf_counter() - loaded_at
    completed = 0
    total = len(manifest["jobs"])
    print(f"LOADED {manifest['mutant_id']} once in {load_seconds:.3f}s; "
          f"pending searches={total}", flush=True)

    for job_index, job in enumerate(manifest["jobs"], start=1):
        output = Path(job["output"]).resolve()
        if (output / "result.json").is_file():
            completed += 1
            continue
        if output.exists():
            preserved = output.with_name(
                output.name
                + f".incomplete_{dt.datetime.now():%Y%m%d_%H%M%S_%f}"
                + f"_p{os.getpid()}_{uuid.uuid4().hex[:8]}")
            output.rename(preserved)
            print(f"PRESERVED incomplete output as {preserved}", flush=True)
        relation = str(job["relation"])
        job_parameters = dict(parameters)
        job_parameters.update(dict(
            manifest.get("parameters_by_relation", {}).get(relation, {})))
        seed = int(job["seed"])
        common = dict(
            config_path=config, rules_path=rules, model_path=model,
            policy_kind=policy_kind, relation=relation, seed=seed,
            budget=budget, output=output, source_cases_path=source_cases,
            shared_evaluator=evaluator,
        )
        if method in {"Random", "GlobalRandom"}:
            run_random(
                **common, split=case_split,
                time_budget_seconds=manifest.get("time_budget_seconds"),
                sampling_stratum=manifest.get("sampling_stratum"),
                sampling_with_replacement=bool(
                    manifest.get("sampling_with_replacement", False)))
        elif method in {"SA-TCG", "SA-TCG*"}:
            run_sa(
                **common, split=case_split,
                initial_temperature=float(job_parameters.get(
                    "initial_temperature", 1.0)),
                minimum_temperature=float(job_parameters.get(
                    "minimum_temperature", 0.01)),
                inner_loop=int(job_parameters.get("inner_loop", 10)),
                cooling_rate=(None if job_parameters.get("cooling_rate") is None
                              else float(job_parameters["cooling_rate"])),
                neighbor_sample_size=int(job_parameters.get(
                    "neighbor_sample_size", 128)),
                start_radius_fraction=float(job_parameters.get(
                    "start_radius_fraction", 0.50)),
                end_radius_fraction=float(job_parameters.get(
                    "end_radius_fraction", 0.05)),
                global_jump_probability=float(job_parameters.get(
                    "global_jump_probability", 0.08)),
                diversity_steps=int(job_parameters.get("diversity_steps", 10)),
                avoid_revisits=bool(job_parameters.get("avoid_revisits", False)),
                diversity_weight_initial=float(job_parameters.get(
                    "diversity_weight_initial", 0.5)),
                diversity_weight_final=float(job_parameters.get(
                    "diversity_weight_final", 0.0)),
                ablate_diversity=(method == "SA-TCG*"),
            )
        elif method == "SimpleGA":
            run_ga(
                **common, split=case_split,
                population_size=int(job_parameters.get("population_size", 20)),
                elite_count=int(job_parameters.get("elite_count", 2)),
                tournament_size=int(job_parameters.get("tournament_size", 3)),
                crossover_probability=float(job_parameters.get(
                    "crossover_probability", 0.8)),
                mutation_sigma_fraction=float(job_parameters.get(
                    "mutation_sigma_fraction", 0.05)),
                diversity_steps=int(job_parameters.get("diversity_steps", 10)),
            )
        else:
            raise ValueError(f"Unknown search method: {method}")
        completed += 1
        print(f"BATCH {manifest['mutant_id']} {completed}/{total} "
              f"{relation} seed={seed}", flush=True)
    print(json.dumps({"method": method, "mutant_id": manifest["mutant_id"],
                      "model_loads": 1, "searches_completed": completed,
                      "model_load_seconds": load_seconds}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Persistent-model batch runner for search experiments")
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    execute(args.manifest.resolve())


if __name__ == "__main__":
    main()
