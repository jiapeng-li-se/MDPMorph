"""Prepare isolated MR4/MR5 search profiles without changing old results.

The CartPole MR5 identity rule is refitted from the existing original-agent
threshold-training data after applying the pre-registered numerical tolerance
floor. No evaluation mutant is consulted during setup.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from mdpmorph_v2.fit_suite_rules import fit


ENVIRONMENTS = (
    "FetchReachDense", "CartPole", "LunarLander", "HalfCheetah",
    "Highway-Parking", "BipedalWalker",
)
METHODS = (
    ("SA-TCG", "sa_tcg"),
    ("GlobalRandom", "global_random"),
    ("SimpleGA", "simple_ga"),
)
SUFFIX = "budget1000_once_all120_mr45_repeatability"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_new_or_identical(path: Path, value: dict) -> None:
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"Existing configuration differs; refusing to overwrite: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare_cartpole_rule(experiments: Path) -> None:
    profile = experiments / "CartPole" / "mr_v2" / "profiles" / "repeatability"
    old_fit = read_json(profile / "fit_config.json")
    new_fit = dict(old_fit, rules_output="rules_search_mr45")
    fit_path = profile / "fit_config_search_mr45.json"
    write_new_or_identical(fit_path, new_fit)
    rules = profile / "rules_search_mr45" / "suite_rules.json"
    if not rules.is_file():
        fit(fit_path)
    payload = read_json(rules)
    for relation in ("MR4", "MR5"):
        rule = payload["rules"][relation]
        if not rule["active"] or float(rule["pair_threshold"]) <= 0:
            raise RuntimeError(f"CartPole {relation} is still inactive or has a zero threshold")
    if float(payload["rules"]["MR5"]["pair_threshold"]) != float(
            new_fit["identity_tolerances"]["MR5"]):
        raise RuntimeError("CartPole MR5 did not receive the registered identity tolerance")

    old_eval = read_json(profile / "evaluation_config.json")
    new_eval = dict(old_eval,
                    rules="rules_search_mr45/suite_rules.json",
                    output_root="output_search_mr45",
                    logs_root="logs_search_mr45",
                    result_status="MR4_MR5_mutant_only_search",
                    skip_original_agent_evaluation=True,
                    original_agent_evaluation_status="not_run_in_this_search")
    write_new_or_identical(profile / "evaluation_config_search_mr45.json", new_eval)


def prepare_search_profiles(experiments: Path) -> None:
    for environment in ENVIRONMENTS:
        env_root = experiments / environment
        mr_config = env_root / "mr_v2" / "mr_config_repeatability.json"
        mr = read_json(mr_config)
        noise = mr.get("assumption_compliance", {}).get("transition_noise", {})
        repeat = mr.get("repeatability", {})
        if (not noise.get("enabled")
                or repeat.get("identity_noise_mode") != "independent_transition_streams"
                or int(repeat.get("identity_replicates", 0)) != 3
                or repeat.get("mr5_reward_sequence") != "cumulative_prefix"):
            raise RuntimeError(f"{environment} lacks independent transition-noise repeats")
        if environment == "CartPole":
            rules = "../mr_v2/profiles/repeatability/rules_search_mr45/suite_rules.json"
            evaluation = "../mr_v2/profiles/repeatability/evaluation_config_search_mr45.json"
        else:
            rules = "../mr_v2/profiles/repeatability/rules/suite_rules.json"
            evaluation = "../mr_v2/profiles/repeatability/evaluation_config.json"
        for method, stem in METHODS:
            source = env_root / f"{stem}_budget1000_once_all120"
            target = env_root / f"{stem}_{SUFFIX}"
            config = read_json(source / "config.json")
            config.update({
                "method": method,
                "mr_config": "../mr_v2/mr_config_repeatability.json",
                "rules": rules,
                "evaluation_config": evaluation,
                "experiment_profile": "mr45_repeatability_all120",
                "output_root": "output_mr45_repeatability",
                "logs_root": "logs_mr45_repeatability",
                "candidate_budget": 1000,
                "independent_runs": 1,
                "seed_base": 930000,
                "search_mutant_split": "evaluation",
                "case_split": "evaluation",
                "mutant_selection": {"mode": "all"},
                "protocol_extension": (
                    "MR4/MR5 only; independently seeded transition-noise repeats; "
                    "120 held-out evaluation mutants; one run; 1000 candidate-pair budget."
                ),
            })
            notes = list(config.get("notes", []))
            note = (
                "Isolated MR4/MR5 rerun. All three methods share the same "
                "repeatability configuration, original-only rules, candidate archive, "
                "mutant inventory, seeds and budget. Existing results are untouched."
            )
            if note not in notes:
                notes.append(note)
            config["notes"] = notes
            write_new_or_identical(target / "config.json", config)
            launcher = target / "run.ps1"
            if not launcher.exists():
                shutil.copyfile(source / "run.ps1", launcher)
            selection = source / "selection.json"
            if selection.is_file() and not (target / "selection.json").exists():
                shutil.copyfile(selection, target / "selection.json")
            rule_payload = read_json((target / rules).resolve())
            for relation in ("MR4", "MR5"):
                rule = rule_payload["rules"][relation]
                if not rule.get("active", True):
                    raise RuntimeError(f"{environment} {relation} is inactive")
                if "original-agent" not in str(rule.get("threshold_source", "")):
                    raise RuntimeError(
                        f"{environment} {relation} threshold is not documented as "
                        "original-agent calibrated")
                if float(rule.get("pair_threshold", -1.0)) < 0:
                    raise RuntimeError(f"{environment} {relation} has an invalid threshold")
                if float(rule.get("validation_suite_fpr", 0.0)) > 0.05:
                    print(
                        f"WARNING {environment} {relation}: original-agent internal "
                        f"validation FPR={rule['validation_suite_fpr']:.3f} exceeds 0.05; "
                        "retain this limitation when interpreting results.",
                        flush=True,
                    )
            print(f"READY {environment} / {method} -> {target}", flush=True)


def main() -> None:
    experiments = Path(__file__).resolve().parents[1]
    prepare_cartpole_rule(experiments)
    prepare_search_profiles(experiments)
    print("Mutant-only search: no original-agent rollout is launched.")
    print("CartPole MR5 uses the existing original-agent threshold-training data and internal validation only.")
    print("HalfCheetah MR5 had 1/10 original-agent false-positive suites in the existing repeatability profile.")


if __name__ == "__main__":
    main()
