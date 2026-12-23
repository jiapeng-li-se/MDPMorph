"""Uniform-random metamorphic test generation baseline from the paper."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from mdpmorph_mrs.runner import file_sha256
from .mr_evaluator import MRCandidateEvaluator
from .resource_monitor import ResourceMonitor


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def run(config_path: Path, rules_path: Path, model_path: Path,
        policy_kind: str, relation: str, seed: int, budget: int,
        output: Path, split: str = "evaluation",
        time_budget_seconds: float | None = None,
        sampling_stratum: str | None = None,
        sampling_with_replacement: bool = False,
        source_cases_path: Path | None = None,
        shared_evaluator: MRCandidateEvaluator | None = None) -> dict[str, Any]:
    if budget < 1:
        raise ValueError("budget must be positive")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite random-search output: {output}")
    evaluator = (shared_evaluator if shared_evaluator is not None else
                 MRCandidateEvaluator(config_path, rules_path, model_path,
                                      policy_kind, source_cases_path))
    evaluator.reset_counters()
    cases = evaluator.cases(split)
    if sampling_stratum is not None:
        strata = evaluator.archive.data.get("sampling_stratum")
        if strata is None:
            raise ValueError(
                "sampling_stratum was requested, but the source archive has "
                "no sampling_stratum field")
        cases = [
            case for case in cases
            if str(strata[int(case["index"])]) == sampling_stratum
        ]
    if not cases:
        qualifier = (f" in stratum {sampling_stratum!r}"
                     if sampling_stratum is not None else "")
        raise ValueError(f"No {split} source states are available{qualifier}")
    rng = np.random.default_rng(seed)
    if sampling_with_replacement:
        indices = rng.integers(0, len(cases), size=budget)
        replacement = True
    elif budget <= len(cases):
        indices = rng.permutation(len(cases))[:budget]
        replacement = False
    else:
        # Exhaust the complete pool once before sampling additional states.
        first = rng.permutation(len(cases))
        rest = rng.integers(0, len(cases), size=budget - len(cases))
        indices = np.concatenate([first, rest])
        replacement = True

    output.mkdir(parents=True)
    trace_path = output / "trace.jsonl"
    started = time.perf_counter()
    monitor = ResourceMonitor(workload_provider=evaluator.resource_counters).start()
    found = False
    successful_case = None
    successful_result = None
    attempts = 0
    applicable = 0
    try:
        with trace_path.open("w", encoding="utf-8") as trace:
            for index in indices:
                if attempts > 0 and time_budget_seconds is not None:
                    if time.perf_counter() - started >= time_budget_seconds:
                        break
                attempts += 1
                case = cases[int(index)]
                result = evaluator.evaluate(case, relation)
                applicable += int(result.applicable)
                elapsed = time.perf_counter() - started
                row = {
                    "iteration": attempts,
                    "case_id": case["case_id"],
                    "case_index": int(case["index"]),
                    "suite_id": int(case["suite_id"]),
                    "sampling_stratum": str(
                        evaluator.archive.data.get(
                            "sampling_stratum", np.full(len(evaluator.archive), "unknown"))[
                                case["index"]]),
                    "raw_score": result.raw_score,
                    "threshold": result.threshold,
                    "applicable": result.applicable,
                    "violated": result.violated,
                    "elapsed_seconds": elapsed,
                    "resource_snapshot": monitor.snapshot(),
                }
                trace.write(json.dumps(row, ensure_ascii=False) + "\n")
                trace.flush()
                if result.violated:
                    found = True
                    successful_case = case
                    successful_result = result
                    break
                if attempts % 25 == 0:
                    print(
                        f"[{evaluator.config['name']}/{relation}/seed={seed}] "
                        f"{attempts}/{budget} random candidates",
                        flush=True,
                    )
    finally:
        resource_usage = monitor.stop()
    elapsed = time.perf_counter() - started
    cpu_seconds = float(resource_usage["process_cpu_seconds"])
    workload = resource_usage.get("workload", evaluator.resource_counters())
    normalized_cost = {
        "effective_pairs": int(found),
        "cpu_seconds_per_effective_pair": cpu_seconds if found else None,
        "rollouts_per_effective_pair": (
            int(workload["agent_environment_rollouts"]) if found else None),
        "environment_steps_per_effective_pair": (
            int(workload["total_environment_steps"]) if found else None),
    }
    payload = {
        "protocol": (
            "uniform random MR test generation from a pre-registered source stratum"
            if sampling_stratum is not None else
            "paper-compatible uniform random MR test generation baseline"),
        "environment": evaluator.config["name"],
        "relation": relation,
        "seed": int(seed),
        "budget_candidate_pairs": int(budget),
        "time_budget_seconds": time_budget_seconds,
        "candidate_pool_size": len(cases),
        "sampling_stratum_filter": sampling_stratum,
        "sampling_without_replacement_until_exhaustion": (
            not sampling_with_replacement),
        "sampling_with_replacement": sampling_with_replacement,
        "replacement_used": replacement,
        "found": found,
        "NETP_contribution": int(found),
        "TFF_seconds": elapsed if found else None,
        "IFF_candidate_pairs": attempts if found else None,
        "executed_candidate_pairs": attempts,
        "applicable_candidate_pairs": applicable,
        "successful_case_id": successful_case["case_id"] if successful_case else None,
        "successful_case_index": int(successful_case["index"]) if successful_case else None,
        "successful_raw_score": successful_result.raw_score if successful_result else None,
        "pair_threshold": float(evaluator.rules[relation]["pair_threshold"]),
        "comparison": "violation iff raw_score >= pair_threshold",
        "model": evaluator.policy_metadata,
        "mr_config": str(config_path.resolve()),
        "mr_config_sha256": file_sha256(config_path.resolve()),
        "rules": str(rules_path.resolve()),
        "rules_sha256": file_sha256(rules_path.resolve()),
        "source_cases": str(evaluator.archive_path),
        "source_cases_sha256": file_sha256(evaluator.archive_path),
        "elapsed_seconds": elapsed,
        "resource_usage": resource_usage,
        "normalized_resource_cost": normalized_cost,
        "trace": trace_path.name,
    }
    atomic_json(output / "result.json", payload)
    print(json.dumps({
        "environment": payload["environment"], "relation": relation,
        "seed": seed, "found": found, "TFF": payload["TFF_seconds"],
        "IFF": payload["IFF_candidate_pairs"], "output": str(output),
    }, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Uniform-random baseline for SA-TCG under an exact candidate budget")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy-kind", choices=["auto", "sb3", "model_mutant"], default="auto")
    parser.add_argument("--relation", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--time-budget-seconds", type=float)
    parser.add_argument("--sampling-stratum")
    parser.add_argument("--sampling-with-replacement", action="store_true")
    parser.add_argument("--split", choices=["threshold_train", "evaluation", "all"], default="evaluation")
    parser.add_argument("--source-cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config.resolve(), args.rules.resolve(), args.model.resolve(),
        args.policy_kind, args.relation.upper(), args.seed, args.budget,
        args.output.resolve(), args.split, args.time_budget_seconds,
        args.sampling_stratum, args.sampling_with_replacement,
        args.source_cases.resolve() if args.source_cases else None)


if __name__ == "__main__":
    main()
