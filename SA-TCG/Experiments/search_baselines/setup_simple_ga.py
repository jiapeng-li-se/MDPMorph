"""Create end-to-end SimpleGA baseline launchers for all environments."""

from __future__ import annotations

import json
from pathlib import Path

from .setup_sa_tcg import ENVIRONMENTS, RUN_SCRIPT


def main() -> None:
    experiments = Path(__file__).resolve().parents[1]
    for environment in ENVIRONMENTS:
        destination = experiments / environment / "simple_ga"
        destination.mkdir(parents=True, exist_ok=True)
        config = {
            "environment": environment,
            "method": "SimpleGA",
            "runner_module": "search_baselines.simple_ga_runner",
            "protocol": "SimpleGA with the common SA-TCG objective and exact budget",
            "mr_config": "../mr_v2/mr_config_medium.json",
            "rules": "../mr_v2/profiles/medium/rules/suite_rules.json",
            "evaluation_config": "../mr_v2/profiles/medium/evaluation_config.json",
            "source_cases": "../mr_v2/candidate_cases/source_test_cases.npz",
            "experiment_profile": "budget200_stratified24",
            "candidate_budget": 200,
            "independent_runs": 10,
            "seed_base": 930000,
            "output_root": "output_budget200_stratified24",
            "logs_root": "logs_budget200_stratified24",
            "mutant_selection": {
                "mode": "stratified_operator_level",
                "deepmutation_per_operator": 2,
                "muprl_per_operator_level": 1,
                "expected_count": 24,
            },
            "algorithm_parameters": {
                "population_size": 20, "elite_count": 2,
                "tournament_size": 3, "crossover_probability": 0.8,
                "mutation_sigma_fraction": 0.05, "diversity_steps": 10,
            },
        }
        (destination / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8")
        python_relative = (
            "..\\..\\..\\.venv-fetchreach\\Scripts\\python.exe"
            if environment == "FetchReachDense" else
            ("..\\.venv-gpu\\Scripts\\python.exe" if environment == "HalfCheetah"
             else "..\\.venv\\Scripts\\python.exe"))
        (destination / "run.ps1").write_text(
            RUN_SCRIPT.format(python_relative=python_relative), encoding="utf-8")
        print(f"CREATED {destination}")


if __name__ == "__main__":
    main()
