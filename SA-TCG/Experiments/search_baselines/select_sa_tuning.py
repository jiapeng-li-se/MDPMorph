"""Freeze per-MR SA-TCG parameters using training-split results only."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .setup_sa_tcg import RUN_SCRIPT
from .setup_sa_tuning import PROFILES


RELATIONS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2",
             "MR3.3", "MR4", "MR5")
BUDGET = 200
EXPECTED_PER_RELATION = 24  # 8 operators x 3 independent runs


def summarize(paths: list[Path]) -> dict[str, float | int]:
    if len(paths) != EXPECTED_PER_RELATION:
        raise RuntimeError(
            f"Tuning profile is incomplete: found {len(paths)}, "
            f"expected {EXPECTED_PER_RELATION} results")
    found = 0
    penalized = []
    auc_terms = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        success = bool(payload["found"])
        iff = (int(payload["IFF_candidate_pairs"])
               if success else BUDGET)
        found += int(success)
        penalized.append(iff)
        # Area under success-vs-budget curve for one run, normalized to [0,1].
        auc_terms.append((BUDGET - iff + 1) / BUDGET if success else 0.0)
    return {
        "runs": len(paths),
        "successes": found,
        "success_rate": found / len(paths),
        "penalized_IFF_mean": sum(penalized) / len(penalized),
        "success_budget_AUC": sum(auc_terms) / len(auc_terms),
    }


def select(environment_root: Path) -> None:
    tuning_root = environment_root / "sa_tcg_tuning"
    metrics: dict[str, dict[str, dict]] = defaultdict(dict)
    for profile in PROFILES:
        base = tuning_root / f"output_{profile}_train_only" / "data"
        for relation in RELATIONS:
            paths = list(base.glob(f"*/{relation}/run_*/result.json"))
            metrics[relation][profile] = summarize(paths)

    selected = {}
    for relation in RELATIONS:
        # Maximize success first, minimize penalized IFF second, maximize AUC
        # third.  Only training-split results enter this decision.
        winner = min(
            PROFILES,
            key=lambda profile: (
                -metrics[relation][profile]["success_rate"],
                metrics[relation][profile]["penalized_IFF_mean"],
                -metrics[relation][profile]["success_budget_AUC"],
                profile,
            ),
        )
        selected[relation] = {
            "profile": winner,
            "parameters": PROFILES[winner],
            "training_metrics": metrics[relation][winner],
        }

    destination = environment_root / "sa_tcg_tuned"
    destination.mkdir(parents=True, exist_ok=True)
    environment = environment_root.name
    config = {
        "environment": environment,
        "method": "SA-TCG",
        "protocol": "SA-TCG frozen after threshold_train-only parameter selection",
        "mr_config": "../mr_v2/mr_config_medium.json",
        "rules": "../mr_v2/profiles/medium/rules/suite_rules.json",
        "evaluation_config": "../mr_v2/profiles/medium/evaluation_config.json",
        "source_cases": "../mr_v2/candidate_cases/source_test_cases.npz",
        "experiment_profile": "budget200_tuned_heldout",
        "search_mutant_split": "evaluation",
        "case_split": "evaluation",
        "candidate_budget": BUDGET,
        "independent_runs": 10,
        "seed_base": 930000,
        "output_root": "output_budget200_tuned_heldout",
        "logs_root": "logs_budget200_tuned_heldout",
        "mutant_selection": {
            "mode": "stratified_operator_level",
            "deepmutation_per_operator": 2,
            "muprl_per_operator_level": 1,
            "expected_count": 24,
        },
        "sa_parameters": {},
        "sa_parameters_by_relation": {
            relation: item["parameters"] for relation, item in selected.items()
        },
        "selection_record": "selection.json",
    }
    (destination / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    (destination / "selection.json").write_text(json.dumps({
        "selection_data": "threshold_train only",
        "evaluation_data_inspected": False,
        "selection_rule": (
            "maximize success rate, then minimize penalized IFF, then maximize "
            "normalized success-budget AUC"),
        "all_training_metrics": metrics,
        "selected": selected,
    }, indent=2), encoding="utf-8")

    python_relative = (
        "..\\..\\..\\.venv-fetchreach\\Scripts\\python.exe"
        if environment == "FetchReachDense"
        else ("..\\.venv-gpu\\Scripts\\python.exe"
              if environment == "HalfCheetah"
              else "..\\.venv\\Scripts\\python.exe"))
    (destination / "run.ps1").write_text(
        RUN_SCRIPT.format(python_relative=python_relative), encoding="utf-8")
    print(json.dumps({"environment": environment,
                      "destination": str(destination),
                      "selected_profiles": {
                          relation: item["profile"]
                          for relation, item in selected.items()}}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-root", type=Path, required=True)
    args = parser.parse_args()
    select(args.environment_root.resolve())


if __name__ == "__main__":
    main()
