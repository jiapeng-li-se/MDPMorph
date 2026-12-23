"""Audit and index resumable 1,000-candidate search results without running jobs."""

from __future__ import annotations

import argparse
import json
import os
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
from .sa_pipeline import selected_relations


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = (
    "FetchReachDense", "CartPole", "LunarLander", "HalfCheetah",
    "Highway-Parking", "BipedalWalker",
)
METHOD_DIRECTORIES = (
    "sa_tcg_budget1000_once_all120",
    "global_random_budget1000_once_all120",
    "simple_ga_budget1000_once_all120",
)


def _lock_active(output_root: Path) -> bool:
    lock = output_root / ".batch_pipeline.lock"
    if not lock.exists():
        return False
    with lock.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return True
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return False
        import fcntl
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return False


def audit(config_path: Path, limit_mutants: int | None = None,
          relation_filter: str | None = None) -> dict[str, Any]:
    config = read_json(config_path)
    root = config_path.parent
    method = _method(config, root)
    mr_config = resolve(root, config["mr_config"])
    rules_path = resolve(root, config["rules"])
    source_cases = resolve(root, config["source_cases"])
    rules = read_json(rules_path)["rules"]
    active = {relation for relation in RELATION_IDS
              if rules[relation].get("active", True)}
    relations = selected_relations("all", active)
    if relation_filter:
        relation = relation_filter.upper()
        if relation not in relations:
            raise ValueError(f"Inactive or unknown relation: {relation}")
        relations = [relation]
    mutants = select_mutants(
        config, build_search_inventory(config, config_path))
    if limit_mutants:
        mutants = mutants[:limit_mutants]
    budget = int(config.get("candidate_budget", 1000))
    run_count = int(config.get("independent_runs", 1))
    seed_base = int(config.get("seed_base", 930000))
    case_split = str(config.get("case_split", "evaluation"))
    output_root = resolve(root, config.get("output_root", "output"))
    parameters = config.get("algorithm_parameters",
                            config.get("sa_parameters", {}))
    by_relation = config.get("sa_parameters_by_relation", {})
    hashes = {
        "mr_config_sha256": file_sha256(mr_config),
        "rules_sha256": file_sha256(rules_path),
        "source_cases_sha256": file_sha256(source_cases),
    }
    counts = {"complete": 0, "missing": 0, "invalid_or_incomplete": 0}
    examples: list[str] = []
    for mutant_index, mutant in enumerate(mutants):
        for relation_index, relation in enumerate(relations):
            effective = dict(parameters)
            effective.update(dict(by_relation.get(relation, {})))
            for run_index in range(run_count):
                seed = seed_base + relation_index * 10000 + mutant_index * 100 + run_index
                run_id = f"run_{run_index + 1:02d}_seed{seed}"
                output = (output_root / "data" / mutant["mutant_id"]
                          / relation / run_id)
                expected = {
                    "method": method,
                    "environment": str(config["environment"]),
                    "relation": relation,
                    "seed": seed,
                    "budget": budget,
                    "model_sha256": str(mutant["sha256"]),
                    **hashes,
                    "case_split": case_split,
                    "sampling_stratum": config.get("sampling_stratum"),
                    "sampling_with_replacement": bool(
                        config.get("sampling_with_replacement", False)),
                    "time_budget_seconds": config.get("time_budget_seconds"),
                    "algorithm_parameters": effective,
                }
                result = output / "result.json"
                if _complete_result(result, expected):
                    counts["complete"] += 1
                elif output.exists():
                    counts["invalid_or_incomplete"] += 1
                    if len(examples) < 5:
                        examples.append(str(output))
                else:
                    counts["missing"] += 1
    return {
        "environment": config["environment"],
        "method": method,
        "expected": len(mutants) * len(relations) * run_count,
        **counts,
        "active_output_lock": _lock_active(output_root),
        "invalid_or_incomplete_examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", choices=ENVIRONMENTS)
    parser.add_argument("--method-directory", choices=METHOD_DIRECTORIES)
    parser.add_argument("--limit-mutants", type=int)
    parser.add_argument("--relation")
    args = parser.parse_args()
    environments = (args.environment,) if args.environment else ENVIRONMENTS
    methods = ((args.method_directory,) if args.method_directory
               else METHOD_DIRECTORIES)
    rows = []
    for environment in environments:
        for directory in methods:
            path = ROOT / environment / directory / "config.json"
            print(f"AUDIT {environment} / {directory}", flush=True)
            rows.append(audit(path, args.limit_mutants, args.relation))
    payload = {
        "protocol": "budget1000_once_all120",
        "safe_to_resume": all(not row["active_output_lock"] for row in rows),
        "rows": rows,
    }
    target = ROOT / "search_resume_audit_budget1000_once_all120.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
