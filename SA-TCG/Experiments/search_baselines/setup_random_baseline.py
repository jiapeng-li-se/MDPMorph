"""Create per-environment Random-baseline configurations and launchers."""

from __future__ import annotations

import json
from pathlib import Path


ENVIRONMENTS = (
    "CartPole", "LunarLander", "BipedalWalker", "Highway-Parking",
    "HalfCheetah", "FetchReachDense",
)


RUN_SCRIPT = r'''param(
  [ValidateSet('Inventory','Run','Summarize')][string]$Stage,
  [ValidateRange(1,8)][int]$Workers=1,
  [int]$LimitMutants=0,
  [int]$Runs=0,
  [string]$Relations='all'
)
$ErrorActionPreference='Stop'
$Python=(Resolve-Path (Join-Path $PSScriptRoot '{python_relative}')).Path
$Experiments=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$env:PYTHONPATH=$Experiments
$Config=Join-Path $PSScriptRoot 'config.json'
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
        destination = experiments / environment / "random_baseline"
        destination.mkdir(parents=True, exist_ok=True)
        config = {
            "environment": environment,
            "protocol": "paper-compatible uniform random baseline for SA-TCG",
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
            "time_budget_seconds": None,
            "notes": [
                "The primary stopping budget is 200 candidate-pair evaluations.",
                "The same deterministic, operator-stratified 24 mutants are used by all methods.",
                "Set time_budget_seconds only when reproducing a pre-registered wall-clock budget.",
                "Only active original-agent-fitted MR rules are searched.",
            ],
        }
        (destination / "config.json").write_text(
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


