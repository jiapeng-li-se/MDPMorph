"""Prepare isolated, resumable RQ5 SA-TCG versus divergence-only SA-TCG*."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


ENVIRONMENTS = (
    "FetchReachDense", "CartPole", "LunarLander", "HalfCheetah",
    "Highway-Parking", "BipedalWalker",
)


def write_profile(env_root: Path, name: str, method: str,
                  repeatability: bool) -> None:
    source = env_root / "sa_tcg_budget1000_once_all120"
    bipedal_default = env_root.name == "BipedalWalker"
    if bipedal_default:
        source = env_root / "sa_tcg"
    if not (source / "config.json").is_file():
        raise FileNotFoundError(f"Missing frozen SA-TCG profile: {source}")
    target = env_root / name
    target.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config.update({
        "method": method,
        "protocol": "RQ5 frozen-parameter diversity ablation",
        "experiment_profile": "rq5_repeatability_mr45" if repeatability else "rq5_mr1to3",
        "output_root": "output",
        "logs_root": "logs",
        "candidate_budget": 1000,
        "independent_runs": 1,
        "seed_base": 930000,
        "search_mutant_split": "evaluation",
        "case_split": "evaluation",
        "mutant_selection": {"mode": "all"},
        "prevalidated_inventory": "../mr_evaluation/output/evaluation_inventory.json",
    })
    if bipedal_default:
        # The five-environment frozen tuning study did not include BipedalWalker.
        # Use its predeclared SA profile identically for both RQ5 arms.
        balanced = json.loads((env_root / "sa_tcg_tuning" /
                               "config_balanced.json").read_text(encoding="utf-8"))
        config["sa_parameters"] = balanced["sa_parameters"]
        config["sa_parameters_by_relation"] = {}
    if repeatability:
        config["mr_config"] = "../mr_v2/mr_config_repeatability.json"
        if env_root.name == "CartPole":
            config["rules"] = (
                "../mr_v2/profiles/repeatability/"
                "rules_search_mr45/suite_rules.json")
            config["evaluation_config"] = (
                "../mr_v2/profiles/repeatability/"
                "evaluation_config_search_mr45.json")
        else:
            config["rules"] = "../mr_v2/profiles/repeatability/rules/suite_rules.json"
            config["evaluation_config"] = (
                "../mr_v2/profiles/repeatability/evaluation_config.json")
    config["notes"] = [
        "Identical 120 evaluation mutants, evaluation cases, seeds, budget and "
        "frozen SA profile for both arms.",
        "MR4/MR5 use independently seeded transition noise and thresholds "
        "calibrated on the original agent with the same repeatability profile."
        if repeatability else
        "MR1--MR3 retain the medium configuration used in the main search study.",
        "Only the diversity objective is removed in SA-TCG*.",
        ("BipedalWalker uses the predeclared balanced SA profile; no evaluation "
         "mutants were used for profile selection."
         if bipedal_default else
         "Frozen parameters copied from threshold-training-only selection."),
    ]
    (target / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    shutil.copyfile(source / "run.ps1", target / "run.ps1")
    if (source / "selection.json").is_file():
        shutil.copyfile(source / "selection.json", target / "selection.json")


def main() -> None:
    experiments = Path(__file__).resolve().parents[1]
    created = []
    for environment in ENVIRONMENTS:
        root = experiments / environment
        write_profile(root, "sa_star_rq5_mr1to3", "SA-TCG*", False)
        created.append(f"{environment}/sa_star_rq5_mr1to3")
        if environment == "BipedalWalker":
            write_profile(root, "sa_tcg_rq5_mr1to3", "SA-TCG", False)
            created.append(f"{environment}/sa_tcg_rq5_mr1to3")
        for method, name in (("SA-TCG", "sa_tcg_rq5_mr45"),
                             ("SA-TCG*", "sa_star_rq5_mr45")):
            write_profile(root, name, method, True)
            created.append(f"{environment}/{name}")
    print(json.dumps({"environment_order": ENVIRONMENTS,
                      "created": created}, indent=2))


if __name__ == "__main__":
    main()
