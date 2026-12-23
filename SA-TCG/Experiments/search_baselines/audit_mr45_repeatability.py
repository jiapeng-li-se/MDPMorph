"""Validate resumable MR4/MR5 repeatability searches across six environments.

This audit only adds a completion marker to a legacy result when all recorded
inputs and protocol metadata match the current isolated search configuration.
It never runs an agent and never edits result.json.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from mdpmorph_mrs.core import RELATION_IDS
from mdpmorph_mrs.runner import file_sha256, read_json

from .batch_pipeline import (
    _complete_result,
    _method,
    build_search_inventory,
    resolve,
    select_mutants,
)
from .validate_budget1000_resume import _lock_active


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = (
    "FetchReachDense", "CartPole", "LunarLander", "HalfCheetah",
    "Highway-Parking", "BipedalWalker",
)
METHOD_DIRECTORIES = (
    "sa_tcg_budget1000_once_all120_mr45_repeatability",
    "global_random_budget1000_once_all120_mr45_repeatability",
    "simple_ga_budget1000_once_all120_mr45_repeatability",
)
RELATIONS = ("MR4", "MR5")


def audit_config(config_path: Path) -> dict[str, Any]:
    config = read_json(config_path)
    root = config_path.parent
    method = _method(config, root)
    mr_config_path = resolve(root, config["mr_config"])
    rules_path = resolve(root, config["rules"])
    cases_path = resolve(root, config["source_cases"])
    mr_config = read_json(mr_config_path)
    rules = read_json(rules_path)["rules"]
    repeat = mr_config.get("repeatability", {})
    noise = mr_config.get("assumption_compliance", {}).get("transition_noise", {})
    protocol_ok = (
        noise.get("enabled") is True
        and repeat.get("identity_noise_mode") == "independent_transition_streams"
        and int(repeat.get("identity_replicates", 0)) == 3
        and repeat.get("mr5_reward_sequence") == "cumulative_prefix"
        and all(rules.get(rel, {}).get("active", False) for rel in RELATIONS)
        and int(config.get("candidate_budget", 0)) == 1000
        and int(config.get("independent_runs", 0)) == 1
    )
    if not protocol_ok:
        raise RuntimeError(f"Repeatability protocol/config is invalid: {config_path}")

    mutants = select_mutants(config, build_search_inventory(config, config_path))
    if len(mutants) != 120:
        raise RuntimeError(f"Expected 120 evaluation mutants, found {len(mutants)}: {config_path}")

    output_root = resolve(root, config.get("output_root", "output"))
    params = config.get("algorithm_parameters", config.get("sa_parameters", {}))
    by_relation = config.get("sa_parameters_by_relation", {})
    hashes = {
        "mr_config_sha256": file_sha256(mr_config_path),
        "rules_sha256": file_sha256(rules_path),
        "source_cases_sha256": file_sha256(cases_path),
    }
    counts = {"complete": 0, "missing": 0, "invalid_or_incomplete": 0}
    examples: list[str] = []
    for mutant_index, mutant in enumerate(mutants):
        for relation in RELATIONS:
            relation_index = RELATION_IDS.index(relation)
            seed = (int(config.get("seed_base", 930000))
                    + relation_index * 10000 + mutant_index * 100)
            run_id = f"run_01_seed{seed}"
            output = output_root / "data" / mutant["mutant_id"] / relation / run_id
            expected = {
                "method": method,
                "environment": str(config["environment"]),
                "relation": relation,
                "seed": seed,
                "budget": 1000,
                "model_sha256": str(mutant["sha256"]),
                **hashes,
                "case_split": str(config.get("case_split", "evaluation")),
                "sampling_stratum": config.get("sampling_stratum"),
                "sampling_with_replacement": bool(
                    config.get("sampling_with_replacement", False)),
                "time_budget_seconds": config.get("time_budget_seconds"),
                "algorithm_parameters": {
                    **params, **dict(by_relation.get(relation, {}))
                },
            }
            result_path = output / "result.json"
            if _complete_result(result_path, expected):
                counts["complete"] += 1
            elif output.exists():
                counts["invalid_or_incomplete"] += 1
                if len(examples) < 5:
                    examples.append(str(output))
            else:
                counts["missing"] += 1
    return {
        "environment": str(config["environment"]),
        "method": method,
        "config": str(config_path),
        "expected": 240,
        **counts,
        "active_output_lock": _lock_active(output_root),
        "thresholds": {
            rel: {
                "pair_threshold": rules[rel].get("pair_threshold"),
                "validation_suite_fpr": rules[rel].get("validation_suite_fpr"),
                "threshold_source": rules[rel].get("threshold_source"),
            }
            for rel in RELATIONS
        },
        "examples": examples,
    }


def main() -> None:
    rows = []
    for environment in ENVIRONMENTS:
        for directory in METHOD_DIRECTORIES:
            config_path = ROOT / environment / directory / "config.json"
            print(f"AUDIT {environment} / {directory}", flush=True)
            rows.append(audit_config(config_path))
    payload = {
        "protocol": "mr45_repeatability_budget1000_once_all120",
        "per_environment_method_expected": 240,
        "safe_to_resume": all(not row["active_output_lock"] for row in rows),
        "fully_complete": all(row["complete"] == row["expected"]
                               and row["missing"] == 0
                               and row["invalid_or_incomplete"] == 0
                               for row in rows),
        "rows": rows,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = ROOT / f"search_mr45_repeatability_audit_{stamp}.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"AUDIT_REPORT {target}", flush=True)
    print(json.dumps(payload, indent=2), flush=True)
    if not payload["safe_to_resume"]:
        raise SystemExit("An output tree is currently locked; do not launch duplicate searches.")


if __name__ == "__main__":
    main()
