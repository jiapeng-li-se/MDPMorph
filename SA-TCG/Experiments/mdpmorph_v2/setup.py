from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ["CartPole", "LunarLander", "BipedalWalker", "Highway-Parking", "HalfCheetah", "FetchReachDense"]

TRANSITION_NOISE = {
    "CartPole": {"state_delta": [0.001, 0.005, 0.0005, 0.005], "units": "m,m/s,rad,rad/s"},
    "LunarLander": {"force": [0.5, 0.5], "torque": 0.05, "units": "Box2D force and torque per transition"},
    "BipedalWalker": {"force": [1.0, 1.0], "torque": 0.1, "units": "Box2D force and torque per transition"},
    "Highway-Parking": {"position_delta": [0.005, 0.005], "speed_delta": 0.01,
                        "heading_delta": 0.0005, "units": "m,m/s,rad per transition"},
    "HalfCheetah": {"qvel_delta": 0.001, "units": "generalized velocity per transition"},
    "FetchReachDense": {"qvel_delta": 0.0001, "units": "generalized velocity per transition"},
}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def relative(path: Path, root: Path) -> str:
    return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()


def profiles(base: dict[str, Any], environment: str) -> dict[str, dict[str, Any]]:
    result = {"small": json.loads(json.dumps(base))}
    medium = json.loads(json.dumps(base))
    large = json.loads(json.dumps(base))
    medium["transforms"].update({
        "perturbation_fraction": max(float(base["transforms"]["perturbation_fraction"]), 0.01),
        "translation_fraction": max(float(base["transforms"]["translation_fraction"]), 0.02),
        "scale_factor": max(float(base["transforms"]["scale_factor"]), 1.02),
    })
    large["transforms"].update({
        "perturbation_fraction": 0.02,
        "translation_fraction": 0.05,
        "scale_factor": 1.05,
    })
    compliant = json.loads(json.dumps(medium))
    if environment == "LunarLander":
        compliant.setdefault("env_kwargs", {})["enable_wind"] = False
    if environment == "Highway-Parking":
        compliant["env_kwargs"] = {
            "config": {"vehicles_count": 0, "collision_reward": 0.0, "add_walls": True}
        }
    compliant["assumption_compliance"] = {
        "enabled": True,
        "protocol": "restricted_piecewise_lipschitz_v1",
        "deterministic_policy": True,
        "zero_transition_noise": True,
        "common_random_numbers": True,
        "continuous_reward": True,
        "require_same_mode_sequence": True,
        "boundary_handling": "mark cross-mode source/follow-up pairs inapplicable",
        "parking_reward_weights": [1.0, 0.3, 0.0, 0.0, 0.02, 0.02],
        "parking_reward_p": 2.0,
    }
    stochastic = json.loads(json.dumps(compliant))
    stochastic["assumption_compliance"]["protocol"] = "bounded_nonzero_transition_noise_v1"
    stochastic["assumption_compliance"]["zero_transition_noise"] = False
    stochastic["assumption_compliance"]["transition_noise"] = {
        "enabled": True, "distribution": "uniform", "seed_offset": 700001,
        "stream_stride": 1000003,
        **TRANSITION_NOISE[environment],
    }
    repeatability = json.loads(json.dumps(stochastic))
    repeatability["repeatability"] = {
        "identity_noise_mode": "independent_transition_streams",
        "identity_replicates": 3,
        "aggregation": "maximum_rmse_against_source",
        "mr5_reward_sequence": "cumulative_prefix",
        "selection_policy": "pre_registered_and_original_only",
    }
    result.update({"medium": medium, "large": large, "compliant": compliant,
                   "stochastic": stochastic, "repeatability": repeatability})
    for item in result.values():
        item["source_cases"] = "cases/source_test_cases.npz"
        item["v2_note"] = "Transformation profile selected without querying mutant outputs."
        if environment == "BipedalWalker":
            item["normalization"] = {
                "absolute_floor": 1e-3,
                "physical_range_floor_fraction": 0.01,
                "fixed_scale": {str(index): 1.0 for index in [8, 13, *range(14, 24)]},
                "reason": "Prevent binary/contact/lidar and near-constant dimensions from producing 1e5-scale distances.",
            }
    compliant["v2_note"] = "Assumption-compliant evaluation profile; configured without mutant-output feedback."
    stochastic["v2_note"] = (
        "Assumption-compliant evaluation with non-zero bounded state-transition noise "
        "and common random numbers."
    )
    repeatability["v2_note"] = (
        "MR4/MR5 repeatability profile with three deterministic independent "
        "transition-noise streams; MR1--MR3 retain common random numbers."
    )
    return result


def powershell(environment: str, python_relative: str) -> str:
    return f'''param(
  [ValidateSet('CandidateCases','SelectCases','Cases','ThresholdData','Fit','Inventory','Original','ValidateOriginal','Mutants','RuntimeFaults','Summarize','All')][string]$Stage='Cases',
  [ValidateSet('Small','Medium','Large','Compliant','Stochastic','Repeatability')][string]$Profile='Medium',
  [ValidateRange(1,16)][int]$Workers=1,
  [int]$LimitMutants=0,
  [switch]$AllowFailedOriginalGate
)
$ErrorActionPreference='Stop'
$Python=(Resolve-Path (Join-Path $PSScriptRoot '{python_relative}')).Path
$Experiments=(Resolve-Path (Join-Path $PSScriptRoot '..\\..')).Path
$env:PYTHONPATH=$Experiments
$ProfileName=$Profile.ToLowerInvariant()
$ProfileRoot=Join-Path $PSScriptRoot (Join-Path 'profiles' $ProfileName)
$MrConfig=Join-Path $PSScriptRoot ('mr_config_' + $ProfileName + '.json')
$FitConfig=Join-Path $ProfileRoot 'fit_config.json'
$EvalConfig=Join-Path $ProfileRoot 'evaluation_config.json'
$OriginalModel=(Get-Content -LiteralPath $EvalConfig -Raw | ConvertFrom-Json).original_model
$OriginalModel=(Resolve-Path (Join-Path $ProfileRoot $OriginalModel)).Path

function Run-CandidateCases {{
  $Candidate=Join-Path $PSScriptRoot 'candidate_cases\\source_test_cases.npz'
  if(Test-Path $Candidate){{Write-Host "SKIP existing candidate archive $Candidate";return}}
  & $Python (Join-Path $Experiments 'generate_mr_test_cases.py') --config (Join-Path $PSScriptRoot 'candidate_cases\\config.json')
  if($LASTEXITCODE){{exit $LASTEXITCODE}}
}}
function Run-SelectCases {{
  $Selected=Join-Path $PSScriptRoot 'cases\\source_test_cases.npz'
  if(Test-Path $Selected){{Write-Host "SKIP existing selected archive $Selected";return}}
  & $Python -m mdpmorph_v2.select_policy_sensitive_cases --config (Join-Path $PSScriptRoot 'case_selection.json')
  if($LASTEXITCODE){{exit $LASTEXITCODE}}
}}
function Run-ThresholdData {{
  $Output=Join-Path $ProfileRoot 'threshold_data\\original'
  if(Test-Path (Join-Path $Output 'manifest.json')){{Write-Host "SKIP existing threshold data $Output";return}}
  $FitSettings=Get-Content -LiteralPath $FitConfig -Raw | ConvertFrom-Json
  $Relations=if($FitSettings.relations_argument){{$FitSettings.relations_argument}}else{{'all'}}
  & $Python -m mdpmorph_v2.raw_runner --config $MrConfig --model $OriginalModel --policy-kind sb3 --relations $Relations --split threshold_train --output $Output
  if($LASTEXITCODE){{exit $LASTEXITCODE}}
}}
function Run-Fit {{
  $Rules=Join-Path $ProfileRoot 'rules\\suite_rules.json'
  if(Test-Path $Rules){{Write-Host "SKIP existing suite rules $Rules";return}}
  & $Python -m mdpmorph_v2.fit_suite_rules --config $FitConfig
  if($LASTEXITCODE){{exit $LASTEXITCODE}}
}}
function Run-Evaluation([string]$Name) {{
  $Args=@('-m','mdpmorph_v2.pipeline','--config',$EvalConfig,'--stage',$Name.ToLowerInvariant(),'--workers',$Workers)
  if($LimitMutants -gt 0){{$Args += @('--limit-mutants',$LimitMutants)}}
  if($AllowFailedOriginalGate){{$Args += '--allow-failed-original-gate'}}
  & $Python @Args
  if($LASTEXITCODE){{exit $LASTEXITCODE}}
}}

switch($Stage){{
  'CandidateCases' {{Run-CandidateCases}}
  'SelectCases' {{Run-CandidateCases;Run-SelectCases}}
  'Cases' {{Run-CandidateCases;Run-SelectCases}}
  'ThresholdData' {{Run-ThresholdData}}
  'Fit' {{Run-Fit}}
  'Inventory' {{Run-Evaluation 'inventory'}}
  'Original' {{Run-Evaluation 'original'}}
  'ValidateOriginal' {{Run-Evaluation 'original_report'}}
  'Mutants' {{Run-Evaluation 'mutants'}}
  'RuntimeFaults' {{Run-Evaluation 'runtime_faults'}}
  'Summarize' {{Run-Evaluation 'summarize'}}
  'All' {{Run-CandidateCases;Run-SelectCases;Run-ThresholdData;Run-Fit;Run-Evaluation 'inventory';Run-Evaluation 'original';Run-Evaluation 'original_report';Run-Evaluation 'mutants';Run-Evaluation 'runtime_faults';Run-Evaluation 'summarize'}}
}}
'''


def main() -> None:
    only_environment = os.environ.get("MDPMORPH_SETUP_ONLY")
    stage_environment = os.environ.get("MDPMORPH_SETUP_STAGE")
    for environment in ENVIRONMENTS:
        if only_environment and environment != only_environment:
            continue
        env_root = ROOT / environment
        old_cases = read(env_root / "mr_test_cases/config.json")
        old_mr = read(env_root / "mr_relations/config.json")
        old_eval_path = env_root / "mr_evaluation/config.json"
        old_eval = read(old_eval_path)
        v2 = env_root / "mr_v2"
        v2.mkdir(parents=True, exist_ok=True)
        output_v2 = (ROOT / "mdpmorph_v2" / "_staged" / environment / "mr_v2"
                     if stage_environment == environment else v2)
        output_v2.mkdir(parents=True, exist_ok=True)
        candidate = json.loads(json.dumps(old_cases))
        candidate.update({
            "candidate_pool_size": 20000,
            "suite_count": 100,
            "threshold_suite_count": 80,
            "generation_seed": int(old_cases["generation_seed"]) + 10000,
            "selection_seed": int(old_cases["selection_seed"]) + 10000,
            "suite_seed": int(old_cases["suite_seed"]) + 10000,
        })
        if "trajectory_directory" in old_cases:
            trajectory = (env_root / "mr_test_cases" / old_cases["trajectory_directory"]).resolve()
            candidate["trajectory_directory"] = relative(trajectory, v2 / "candidate_cases")
        write(output_v2 / "candidate_cases/config.json", candidate)
        mr_profiles = profiles(old_mr, environment)
        for name, payload in mr_profiles.items():
            write(output_v2 / f"mr_config_{name}.json", payload)
        original_model = (old_eval_path.parent / old_eval["original_model"]).resolve()
        manifest_model = (old_eval_path.parent / old_eval["model_level_manifest"]).resolve()
        manifest_training = (old_eval_path.parent / old_eval["training_fault_manifest"]).resolve()
        schema = read(env_root / "mr_test_cases/manifest.json")["observation_schema"]["parts"]
        if environment == "CartPole":
            mutable = {"observation": [0, 1, 2, 3]}
        elif environment == "LunarLander":
            mutable = {"observation": list(range(6))}
        elif environment == "BipedalWalker":
            mutable = {"observation": [0, 1, 2, 3]}
        elif environment == "HalfCheetah":
            mutable = {"observation": list(range(int(schema["observation"]["flat_size"])))}
        elif environment == "FetchReachDense":
            mutable = {"desired_goal": [0, 1, 2]}
        else:
            mutable = {"achieved_goal": [0, 1, 2, 3]}
        selection = {
            "candidate_config": "candidate_cases/config.json",
            "mr_config": "mr_config_medium.json",
            "original_model": relative(original_model, v2),
            "output": "cases",
            "selection_seed": 841003,
            "threshold_suite_count": 40,
            "evaluation_suite_count": 10,
            "per_suite": {"random": 50, "policy_boundary": 30, "diversity": 20},
            "sensitivity_parts": mutable,
            "sensitivity": {
                "fraction": 0.01,
                "repeats": 4,
                "batch_size": 512,
                "uses_mutants": False,
            },
        }
        write(output_v2 / "case_selection.json", selection)
        fault_jobs = []
        for fault, levels in {
            "stochastic_policy": [0.0],
            "action_noise": [0.01, 0.03],
            "observation_noise": [0.005, 0.02],
        }.items():
            for level_index, severity in enumerate(levels, 1):
                for seed_index, seed in enumerate(range(6101, 6106), 1):
                    fault_jobs.append({
                        "id": f"{fault}_L{level_index}_seed{seed_index}",
                        "fault": fault,
                        "severity": severity,
                        "seed": seed,
                    })
        for name in ("small", "medium", "large", "compliant", "stochastic", "repeatability"):
            profile_root = v2 / "profiles" / name
            output_profile_root = output_v2 / "profiles" / name
            fit_config = {
                "environment": environment,
                "raw_original": "threshold_data/original",
                "rules_output": "rules",
                "cases_per_suite": 100,
                "calibration_suite_count": 32,
                "pair_threshold_quantile": 0.95,
                "target_suite_false_positive_rate": 0.05,
                "binary_mr1": environment == "CartPole",
                "identity_tolerances": {"MR4": 1e-8, "MR5": 1e-6},
            }
            if name == "repeatability":
                fit_config.update({
                    "relations_argument": "MR4,MR5",
                    "fit_relations": ["MR4", "MR5"],
                    "base_rules": "../compliant/rules/suite_rules.json",
                    "deactivate_base_rules": True,
                })
            write(output_profile_root / "fit_config.json", fit_config)
            evaluation = {
                "environment": environment,
                "mr_config": relative(v2 / f"mr_config_{name}.json", profile_root),
                "rules": "rules/suite_rules.json",
                "original_model": relative(original_model, profile_root),
                "original_policy_kind": "sb3",
                "model_level_manifest": relative(manifest_model, profile_root),
                "training_fault_manifest": relative(manifest_training, profile_root),
                "training_fault_roles": old_eval.get("training_fault_roles", ["fault_evaluation"]),
                "mutant_family_priority": old_eval.get(
                    "mutant_family_priority", ["muPRL", "DeepMutation"]
                ),
                "expected_model_level_mutants": 80,
                "expected_training_fault_mutants": 40,
                "expected_total_mutants": 120,
                "expected_evaluation_suites": 10,
                "cases_per_suite": 100,
                "expected_evaluation_cases": 1000,
                "output_root": "output",
                "logs_root": "logs",
                "runtime_faults": fault_jobs,
            }
            if name == "compliant":
                evaluation["result_status"] = "assumption_compliant_primary_candidate"
                evaluation["runtime_faults_scope"] = "out_of_assumption_negative_controls_not_part_of_primary_claim"
            elif name == "stochastic":
                evaluation["runtime_faults"] = []
                evaluation["result_status"] = "primary_nonzero_transition_noise_assumption_compliant"
                evaluation["runtime_faults_scope"] = (
                    "disabled_in_primary_profile_because_policy_action_and_observation_noise_violate_assumption_3"
                )
                evaluation["transition_noise_scope"] = (
                    "bounded non-zero process noise only; paired executions reuse the same noise sequence"
                )
            elif name == "repeatability":
                evaluation["runtime_faults"] = []
                evaluation["result_status"] = "secondary_repeatability_sensitivity_evaluation"
                evaluation["runtime_faults_scope"] = "not_used; evaluates the existing 120 mutants"
                evaluation["transition_noise_scope"] = (
                    "MR1--MR3 use common transition-noise streams; MR4/MR5 use three "
                    "pre-registered independent transition-noise streams"
                )
                evaluation["repeatability_scope"] = (
                    "Thresholds are calibrated on the original agent only. No mutant output is "
                    "used to choose streams, replicate count, thresholds, or suite rules."
                )
            write(output_profile_root / "evaluation_config.json", evaluation)
        python_relative = (
            "..\\..\\..\\.venv-fetchreach\\Scripts\\python.exe"
            if environment == "FetchReachDense"
            else "..\\.venv-gpu\\Scripts\\python.exe"
            if environment == "HalfCheetah"
            else "..\\.venv\\Scripts\\python.exe"
        )
        (output_v2 / "run.ps1").write_text(powershell(environment, python_relative), encoding="utf-8")
        print(f"prepared {output_v2}")


if __name__ == "__main__":
    main()
