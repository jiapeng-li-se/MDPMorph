"""Resumable SA-TCG experiment launcher and summarizer."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

from mdpmorph_evaluation.pipeline import build_inventory, write_inventory
from mdpmorph_mrs.core import RELATION_IDS
from mdpmorph_mrs.runner import read_json


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def selected_relations(value: str, active: set[str]) -> list[str]:
    if value.lower() == "all":
        return [relation for relation in RELATION_IDS if relation in active]
    result = [item.strip().upper() for item in value.split(",") if item.strip()]
    unknown = set(result) - set(RELATION_IDS)
    if unknown:
        raise ValueError(f"Unknown relations: {sorted(unknown)}")
    inactive = set(result) - active
    if inactive:
        raise ValueError(f"Requested inactive relations: {sorted(inactive)}")
    return result


def experiment(config_path: Path, workers: int, limit_mutants: int | None,
               run_limit: int | None, relation_argument: str) -> None:
    config = read_json(config_path)
    root = config_path.parent
    evaluation_config = resolve(root, config["evaluation_config"])
    mr_config = resolve(root, config["mr_config"])
    rules_path = resolve(root, config["rules"])
    source_cases = resolve(root, config["source_cases"])
    rules = read_json(rules_path)["rules"]
    active = {relation for relation in RELATION_IDS
              if rules[relation].get("active", True)}
    relations = selected_relations(relation_argument, active)
    inventory = build_inventory(evaluation_config)
    if limit_mutants:
        inventory = inventory[:limit_mutants]
    configured_runs = int(config.get("independent_runs", 10))
    run_count = min(configured_runs, run_limit) if run_limit else configured_runs
    budget = int(config.get("candidate_budget", 1000))
    output_root = resolve(root, config.get("output_root", "output"))
    logs_root = resolve(root, config.get("logs_root", "logs"))
    seed_base = int(config.get("seed_base", 930000))
    method = str(config.get("method", "SA-TCG"))
    runner_module = str(config.get(
        "runner_module", "search_baselines.sa_runner"))

    tasks = []
    for mutant_index, mutant in enumerate(inventory):
        for relation_index, relation in enumerate(relations):
            for run_index in range(run_count):
                seed = seed_base + relation_index * 10000 + mutant_index * 100 + run_index
                run_id = f"run_{run_index + 1:02d}_seed{seed}"
                tasks.append((mutant, relation, seed,
                              output_root / "data" / mutant["mutant_id"] / relation / run_id,
                              logs_root / mutant["mutant_id"] / relation / f"{run_id}.log"))

    def execute(task) -> None:
        mutant, relation, seed, output, log = task
        result_path = output / "result.json"
        if result_path.is_file():
            previous = read_json(result_path)
            resources = previous.get("resource_usage", {})
            if (resources.get("schema_version") == 1
                    and isinstance(resources.get("workload"), dict)):
                print(f"SKIP {mutant['mutant_id']} {relation} seed={seed}", flush=True)
                return
            print(
                f"RERUN {mutant['mutant_id']} {relation} seed={seed}: "
                "previous result has no resource record",
                flush=True,
            )
        if output.exists():
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            preserved = output.with_name(output.name + f".incomplete_{stamp}")
            shutil.move(str(output), str(preserved))
            print(f"PRESERVED incomplete output as {preserved}", flush=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-u", "-m", runner_module,
            "--config", str(mr_config), "--rules", str(rules_path),
            "--model", mutant["model"], "--policy-kind", mutant["policy_kind"],
            "--relation", relation, "--seed", str(seed),
            "--budget", str(budget), "--split", "evaluation",
            "--source-cases", str(source_cases),
            "--output", str(output),
        ]
        parameters = config.get("algorithm_parameters",
                                config.get("sa_parameters", {}))
        option_names = {
            "initial_temperature": "--initial-temperature",
            "minimum_temperature": "--minimum-temperature",
            "inner_loop": "--inner-loop",
            "cooling_rate": "--cooling-rate",
            "neighbor_sample_size": "--neighbor-sample-size",
            "start_radius_fraction": "--start-radius-fraction",
            "end_radius_fraction": "--end-radius-fraction",
            "global_jump_probability": "--global-jump-probability",
            "diversity_steps": "--diversity-steps",
            "diversity_weight_initial": "--diversity-weight-initial",
            "diversity_weight_final": "--diversity-weight-final",
            "population_size": "--population-size",
            "elite_count": "--elite-count",
            "tournament_size": "--tournament-size",
            "crossover_probability": "--crossover-probability",
            "mutation_sigma_fraction": "--mutation-sigma-fraction",
        }
        for key, option in option_names.items():
            if parameters.get(key) is not None:
                command.extend([option, str(parameters[key])])
        if bool(parameters.get("avoid_revisits", False)):
            command.append("--avoid-revisits")
        print(f"{method} {mutant['mutant_id']} {relation} seed={seed}", flush=True)
        environment = os.environ.copy()
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.run(
                command, stdout=handle, stderr=subprocess.STDOUT,
                text=True, env=environment)
        if process.returncode:
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
            raise RuntimeError(
                f"{method} failed: {mutant['mutant_id']} {relation} seed={seed}\n{tail}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def inventory(config_path: Path) -> None:
    config = read_json(config_path)
    evaluation_config = resolve(config_path.parent, config["evaluation_config"])
    items = build_inventory(evaluation_config)
    destination = config_path.parent / "inventory.json"
    atomic_json(destination, {"environment": config["environment"], "mutants": items})
    # Also invoke the established validator and its expected-count checks.
    write_inventory(evaluation_config, items)
    print(json.dumps({"environment": config["environment"],
                      "mutants": len(items), "status": "ready"}, indent=2))


def summarize(config_path: Path) -> None:
    config = read_json(config_path)
    root = config_path.parent
    evaluation_config = resolve(root, config["evaluation_config"])
    inventory_items = build_inventory(evaluation_config)
    metadata = {item["mutant_id"]: item for item in inventory_items}
    output_root = resolve(root, config.get("output_root", "output"))
    rows = []
    for path in (output_root / "data").glob("*/*/run_*/result.json"):
        payload = read_json(path)
        resources = payload.get("resource_usage", {})
        workload = resources.get("workload", {})
        mutant_id = path.parents[2].name
        item = metadata[mutant_id]
        rows.append({
            "mutant_id": mutant_id, "family": item["family"],
            "operator": item["operator"], "mutation_level": item["mutation_level"],
            "relation": payload["relation"], "seed": payload["seed"],
            "found": int(payload["found"]),
            "TFF_seconds": payload["TFF_seconds"],
            "IFF_candidate_pairs": payload["IFF_candidate_pairs"],
            "executed_candidate_pairs": payload["executed_candidate_pairs"],
            "resource_recorded": int(resources.get("schema_version") == 1),
            "process_cpu_seconds": resources.get("process_cpu_seconds"),
            "peak_rss_mib": resources.get("peak_rss_mib"),
            "gpu_utilization_average_percent": resources.get(
                "gpu_utilization_average_percent"),
            "gpu_memory_peak_mib_device_wide": resources.get(
                "gpu_memory_peak_mib_device_wide"),
            "gpu_energy_joules_estimated_device_wide": resources.get(
                "gpu_energy_joules_estimated_device_wide"),
            "agent_environment_rollouts": workload.get(
                "agent_environment_rollouts"),
            "total_environment_steps": workload.get("total_environment_steps"),
        })
    if not rows:
        raise FileNotFoundError(f"No completed SA-TCG runs below {output_root}")
    results = output_root / "results"
    results.mkdir(parents=True, exist_ok=True)
    with (results / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summaries = []
    group_keys = sorted({(row["family"], row["relation"]) for row in rows})
    budget = int(config.get("candidate_budget", 1000))
    for family, relation in group_keys:
        selected = [row for row in rows if row["family"] == family and row["relation"] == relation]
        successes = [row for row in selected if row["found"]]
        resource_selected = [row for row in selected if row["resource_recorded"]]
        resource_successes = [row for row in resource_selected if row["found"]]
        tff = np.asarray([float(row["TFF_seconds"]) for row in successes])
        iff = np.asarray([float(row["IFF_candidate_pairs"]) for row in successes])
        penalized_iff = np.asarray([
            float(row["IFF_candidate_pairs"]) if row["found"] else float(budget)
            for row in selected])
        cpu_values = np.asarray([
            float(row["process_cpu_seconds"]) for row in selected
            if row["process_cpu_seconds"] is not None])
        memory_values = np.asarray([
            float(row["peak_rss_mib"]) for row in selected
            if row["peak_rss_mib"] is not None])
        rollout_values = np.asarray([
            float(row["agent_environment_rollouts"]) for row in selected
            if row["agent_environment_rollouts"] is not None])
        step_values = np.asarray([
            float(row["total_environment_steps"]) for row in selected
            if row["total_environment_steps"] is not None])
        gpu_util_values = np.asarray([
            float(row["gpu_utilization_average_percent"]) for row in selected
            if row["gpu_utilization_average_percent"] is not None])
        gpu_memory_values = np.asarray([
            float(row["gpu_memory_peak_mib_device_wide"]) for row in selected
            if row["gpu_memory_peak_mib_device_wide"] is not None])
        resource_success_count = len(resource_successes)
        summaries.append({
            "family": family, "relation": relation,
            "successful_runs_NETP": len(successes), "total_runs": len(selected),
            "success_rate": len(successes) / len(selected),
            "TFF_mean_successes": float(tff.mean()) if len(tff) else None,
            "TFF_median_successes": float(np.median(tff)) if len(tff) else None,
            "IFF_mean_successes": float(iff.mean()) if len(iff) else None,
            "IFF_median_successes": float(np.median(iff)) if len(iff) else None,
            "IFF_penalized_mean": float(penalized_iff.mean()),
            "resource_recorded_runs": len(resource_selected),
            "resource_coverage": len(resource_selected) / len(selected),
            "process_cpu_seconds_mean": (
                float(cpu_values.mean()) if len(cpu_values) else None),
            "process_cpu_seconds_median": (
                float(np.median(cpu_values)) if len(cpu_values) else None),
            "peak_rss_mib_mean": (
                float(memory_values.mean()) if len(memory_values) else None),
            "peak_rss_mib_maximum": (
                float(memory_values.max()) if len(memory_values) else None),
            "agent_environment_rollouts_total": (
                int(rollout_values.sum()) if len(rollout_values) else None),
            "total_environment_steps": (
                int(step_values.sum()) if len(step_values) else None),
            # These aggregate ratios include unsuccessful runs in the numerator;
            # their cost is part of obtaining the observed number of effective pairs.
            "cpu_seconds_per_effective_pair": (
                float(cpu_values.sum()) / resource_success_count
                if len(cpu_values) and resource_success_count else None),
            "rollouts_per_effective_pair": (
                float(rollout_values.sum()) / resource_success_count
                if len(rollout_values) and resource_success_count else None),
            "environment_steps_per_effective_pair": (
                float(step_values.sum()) / resource_success_count
                if len(step_values) and resource_success_count else None),
            "gpu_utilization_average_percent_mean": (
                float(gpu_util_values.mean()) if len(gpu_util_values) else None),
            "gpu_memory_peak_mib_device_wide_maximum": (
                float(gpu_memory_values.max()) if len(gpu_memory_values) else None),
        })
    with (results / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    atomic_json(results / "summary.json", {
        "protocol": config.get("protocol", "evaluation-budgeted search"),
        "environment": config["environment"], "run_count": len(rows),
        "resource_accounting": {
            "cpu_and_rss_scope": "current search process",
            "gpu_scope": "device-wide; valid for comparison only under exclusive GPU use",
            "normalized_cost_denominator": "total effective MR-violating pairs",
            "shared_offline_costs_excluded": [
                "agent training", "mutant generation", "MR threshold fitting"],
        },
        "summary": summaries,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="SA-TCG experiment pipeline")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=["inventory", "run", "summarize"], required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-mutants", type=int)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--relations", default="all")
    args = parser.parse_args()
    config_path = args.config.resolve()
    if args.stage == "inventory":
        inventory(config_path)
    elif args.stage == "run":
        experiment(config_path, args.workers, args.limit_mutants,
                   args.runs, args.relations)
    else:
        summarize(config_path)


if __name__ == "__main__":
    main()

