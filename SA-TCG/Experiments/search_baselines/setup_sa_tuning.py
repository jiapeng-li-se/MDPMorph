"""Create leakage-safe SA-TCG tuning profiles for all environments.

Every profile uses only threshold-training source cases and model-level
mutants.  The selected profile is later frozen and evaluated on the disjoint
evaluation split.  Numeric improvement targets are never used to select or
discard evaluation results.
"""

from __future__ import annotations

import json
from pathlib import Path

from .setup_sa_tcg import ENVIRONMENTS


PROFILES = {
    "exploit": {
        "initial_temperature": 1.0, "minimum_temperature": 0.01,
        "inner_loop": 5, "cooling_rate": None,
        "neighbor_sample_size": 256,
        "start_radius_fraction": 0.50, "end_radius_fraction": 0.02,
        "global_jump_probability": 0.12, "diversity_steps": 6,
        "avoid_revisits": True,
        "diversity_weight_initial": 0.15,
        "diversity_weight_final": 0.0,
    },
    "balanced": {
        "initial_temperature": 1.0, "minimum_temperature": 0.01,
        "inner_loop": 5, "cooling_rate": None,
        "neighbor_sample_size": 256,
        "start_radius_fraction": 0.75, "end_radius_fraction": 0.03,
        "global_jump_probability": 0.20, "diversity_steps": 8,
        "avoid_revisits": True,
        "diversity_weight_initial": 0.25,
        "diversity_weight_final": 0.0,
    },
    "explore": {
        "initial_temperature": 1.0, "minimum_temperature": 0.01,
        "inner_loop": 10, "cooling_rate": None,
        "neighbor_sample_size": 256,
        "start_radius_fraction": 1.00, "end_radius_fraction": 0.05,
        "global_jump_probability": 0.30, "diversity_steps": 10,
        "avoid_revisits": True,
        "diversity_weight_initial": 0.40,
        "diversity_weight_final": 0.0,
    },
}


RUN_SCRIPT = r'''param(
  [ValidateSet('Inventory','Run','Summarize')][string]$Stage,
  [ValidateSet('exploit','balanced','explore')][string]$Profile='balanced',
  [ValidateRange(1,8)][int]$Workers=1,
  [int]$LimitMutants=0,
  [int]$Runs=0,
  [string]$Relations='all'
)
$ErrorActionPreference='Stop'
$Python=(Resolve-Path (Join-Path $PSScriptRoot '{python_relative}')).Path
$Experiments=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$env:PYTHONPATH=$Experiments
$Config=Join-Path $PSScriptRoot ("config_{{0}}.json" -f $Profile)
$Arguments=@('-m','search_baselines.batch_pipeline','--config',$Config,
  '--stage',$Stage.ToLowerInvariant(),'--workers',$Workers,'--relations',$Relations)
if($LimitMutants -gt 0){{$Arguments += @('--limit-mutants',$LimitMutants)}}
if($Runs -gt 0){{$Arguments += @('--runs',$Runs)}}
& $Python @Arguments
if($LASTEXITCODE){{exit $LASTEXITCODE}}
'''


def main() -> None:
    experiments = Path(__file__).resolve().parents[1]
    for environment in ENVIRONMENTS:
        destination = experiments / environment / "sa_tcg_tuning"
        destination.mkdir(parents=True, exist_ok=True)
        for name, parameters in PROFILES.items():
            config = {
                "environment": environment,
                "method": "SA-TCG",
                "protocol": "SA-TCG parameter selection on threshold_train only",
                "mr_config": "../mr_v2/mr_config_medium.json",
                "rules": "../mr_v2/profiles/medium/rules/suite_rules.json",
                "evaluation_config": "../mr_v2/profiles/medium/evaluation_config.json",
                "source_cases": "../mr_v2/candidate_cases/source_test_cases.npz",
                "experiment_profile": f"sa_tuning_{name}_train_only",
                "search_mutant_split": "threshold_train",
                "case_split": "threshold_train",
                "candidate_budget": 200,
                "independent_runs": 3,
                "seed_base": 940000,
                "output_root": f"output_{name}_train_only",
                "logs_root": f"logs_{name}_train_only",
                "mutant_selection": {
                    "mode": "stratified_operator_level",
                    "deepmutation_per_operator": 1,
                    "muprl_per_operator_level": 0,
                    "expected_count": 8,
                },
                "sa_parameters": parameters,
                "parameter_selection": (
                    "Select by training success rate, then penalized IFF and "
                    "success-budget AUC; never inspect evaluation-mutant outcomes."),
            }
            (destination / f"config_{name}.json").write_text(
                json.dumps(config, indent=2), encoding="utf-8")
        python_relative = (
            "..\\..\\..\\.venv-fetchreach\\Scripts\\python.exe"
            if environment == "FetchReachDense"
            else ("..\\.venv-gpu\\Scripts\\python.exe"
                  if environment == "HalfCheetah"
                  else "..\\.venv\\Scripts\\python.exe"))
        (destination / "run.ps1").write_text(
            RUN_SCRIPT.format(python_relative=python_relative), encoding="utf-8")
        print(f"CREATED {destination}")


if __name__ == "__main__":
    main()
