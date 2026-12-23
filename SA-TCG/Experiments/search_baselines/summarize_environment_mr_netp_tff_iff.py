"""Summarize NETP, success-only TFF, and success-only IFF by environment/MR/method.

Reads only canonical budget1000_once_all120 result files. It accepts a result
only when its completion marker matches the result's current size and mtime,
so an in-progress BipedalWalker run is not counted as complete. Source results
are never modified; a timestamped report folder is created.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = (
    "CartPole", "LunarLander", "BipedalWalker", "Highway-Parking",
    "HalfCheetah", "FetchReachDense",
)
METHODS = {
    "SA-TCG": "sa_tcg_budget1000_once_all120",
    "Random": "global_random_budget1000_once_all120",
    "SimpleGA": "simple_ga_budget1000_once_all120",
}
RELATIONS = (
    "MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2",
    "MR3.3", "MR4", "MR5",
)
SCALAR = re.compile(
    rb'"([^"\\]+)"\s*:\s*'
    rb'(null|true|false|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
)


def km_rmst(records: list[dict[str, Any]]) -> float | None:
    """Kaplan-Meier RMST through the largest observed/censoring time."""
    if not records:
        return None
    by_time: dict[float, list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        bucket = by_time[record["tff"] if record["found"]
                         else record["elapsed"]]
        bucket[0 if record["found"] else 1] += 1
    at_risk = len(records)
    survival = 1.0
    area = 0.0
    previous = 0.0
    for observed_time in sorted(by_time):
        area += survival * (observed_time - previous)
        events, censored = by_time[observed_time]
        if at_risk and events:
            survival *= 1.0 - events / at_risk
        at_risk -= events + censored
        previous = observed_time
    return area


def scalar_fields(blob: bytes) -> dict[str, str]:
    return {match.group(1).decode("ascii"): match.group(2).decode("ascii")
            for match in SCALAR.finditer(blob)}


def read_completed_result(path: Path) -> dict[str, Any] | None:
    marker_path = path.parent / "completion.json"
    if not marker_path.is_file():
        return None
    stat = path.stat()
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if (int(marker.get("result_size_bytes", -1)) != stat.st_size
            or int(marker.get("result_mtime_ns", -1)) != stat.st_mtime_ns):
        return None
    with path.open("rb") as handle:
        head = handle.read(8192)
        handle.seek(max(0, stat.st_size - 32768))
        tail = handle.read()
    top = scalar_fields(head)
    end = scalar_fields(tail)
    found_raw = top.get("found")
    if found_raw not in ("true", "false"):
        return None
    found = found_raw == "true"
    netp = end.get("NETP_contribution")
    if netp is None:
        netp = "1" if found else "0"
    if found and (end.get("TFF_seconds") in (None, "null")
                  or end.get("IFF_candidate_pairs") in (None, "null")):
        return None
    if end.get("elapsed_seconds") in (None, "null"):
        return None
    if end.get("process_cpu_seconds") in (None, "null"):
        return None
    return {
        "found": found,
        "netp": float(netp),
        "tff": float(end["TFF_seconds"]) if found else None,
        "iff": float(end["IFF_candidate_pairs"]) if found else None,
        "elapsed": float(end["elapsed_seconds"]),
        "cpu": float(end["process_cpu_seconds"]),
    }


def summarize(completion_cutoff: datetime | None = None,
             environments: tuple[str, ...] = ENVIRONMENTS) -> tuple[list[dict[str, Any]], dict[str, Any],
                         dict[tuple[str, str, str], list[dict[str, Any]]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    counts: dict[str, dict[str, int]] = {}
    pending: list[tuple[str, str, Path]] = []
    for environment in environments:
        for method, directory in METHODS.items():
            key = f"{environment}/{method}"
            counts[key] = {"complete_result_files": 0,
                           "excluded_unmarked_or_incomplete": 0}
            base = (ROOT / environment / directory /
                    "output_budget1000_once_all120" / "data")
            result_paths = list(base.glob("*/*/run_*/result.json"))
            if completion_cutoff is not None:
                cutoff_epoch = completion_cutoff.timestamp()
                historical_paths = []
                for result_path in result_paths:
                    marker_path = result_path.parent / "completion.json"
                    timestamp_path = marker_path if marker_path.is_file() else result_path
                    if timestamp_path.stat().st_mtime <= cutoff_epoch:
                        historical_paths.append(result_path)
                result_paths = historical_paths
            pending.extend((environment, method, path) for path in result_paths
                           if path.parents[1].name in RELATIONS)

    print(f"READING {len(pending)} candidate result files with 16 I/O workers",
          flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        for index, ((environment, method, result_path), record) in enumerate(
                zip(pending, pool.map(read_completed_result,
                                      (item[2] for item in pending))), start=1):
            relation = result_path.parents[1].name
            key = f"{environment}/{method}"
            if record is None:
                counts[key]["excluded_unmarked_or_incomplete"] += 1
            else:
                groups[(environment, relation, method)].append(record)
                counts[key]["complete_result_files"] += 1
            if index % 3000 == 0:
                print(f"READ {index}/{len(pending)}", flush=True)
    for key, group_counts in counts.items():
        print(f"READ {key}: {group_counts['complete_result_files']} complete; "
              f"{group_counts['excluded_unmarked_or_incomplete']} excluded",
              flush=True)

    rows: list[dict[str, Any]] = []
    for environment in environments:
        for relation in RELATIONS:
            for method in METHODS:
                records = groups[(environment, relation, method)]
                successes = [record for record in records if record["found"]]
                # Time-to-event is observed at TFF for a success and is
                # right-censored at the run's actual elapsed time on failure.
                observed_times = [record["tff"] if record["found"]
                                  else record["elapsed"] for record in records]
                rows.append({
                    "environment": environment,
                    "MR": relation,
                    "algorithm": method,
                    "completed_runs": len(records),
                    "NETP_total": sum(record["netp"] for record in records),
                    "NETP_mean_per_run": (
                        mean(record["netp"] for record in records)
                        if records else None
                    ),
                    "successful_runs_for_TFF_IFF": len(successes),
                    "TFF_or_censor_elapsed_mean_seconds": (
                        mean(observed_times) if observed_times else None
                    ),
                    "RMST_KM_seconds_to_max_observed_time": km_rmst(records),
                    "TFF_mean_seconds_success_only": (
                        mean(record["tff"] for record in successes)
                        if successes else None
                    ),
                    "IFF_mean_candidates_success_only": (
                        mean(record["iff"] for record in successes)
                        if successes else None
                    ),
                    "IFF_penalized_mean_budget1000": (
                        mean(record["iff"] if record["found"] else 1000
                             for record in records) if records else None
                    ),
                    "CPU_seconds_mean_all": (
                        mean(record["cpu"] for record in records)
                        if records else None
                    ),
                    "CPU_seconds_per_effective_pair": (
                        sum(record["cpu"] for record in records)
                        / sum(record["netp"] for record in records)
                        if records and sum(record["netp"] for record in records) > 0
                        else None
                    ),
                })
    metadata = {
        "protocol": "budget1000_once_all120",
        "environments": list(environments),
        "methods": list(METHODS),
        "relations": list(RELATIONS),
        "NETP_definition": "mean and total NETP_contribution over completed result files; NETP_contribution is 1 for a found pair and 0 otherwise",
        "TFF_IFF_definition": "means over successful completed result files only",
        "CPU_seconds_mean_all_definition": "arithmetic mean of process_cpu_seconds over all completed result files, including unsuccessful searches",
        "CPU_seconds_per_effective_pair_definition": "sum of process_cpu_seconds over all completed result files divided by total NETP_contribution; unsuccessful searches remain in the CPU numerator",
        "TFF_or_censor_elapsed_mean_seconds_definition": "arithmetic mean of TFF for successful runs and actual elapsed_seconds at budget exhaustion for unsuccessful runs",
        "RMST_KM_seconds_to_max_observed_time_definition": "Kaplan-Meier integral from zero to the largest observed TFF or censoring time within each environment/MR/method group; this may differ from a fixed-horizon RMST",
        "BipedalWalker_note": "partial active results are included only when a valid completion marker exists; see completion_counts",
        "source_results_modified": False,
        "completion_counts": counts,
    }
    return rows, metadata, groups


def augment_existing_csv(csv_path: Path) -> None:
    """Append CPU metrics while verifying that the old summary is unchanged."""
    csv_path = csv_path.resolve()
    metadata_path = csv_path.with_name("metadata.json")
    if not csv_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Expected CSV and metadata.json beside {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        old_rows = list(csv.DictReader(handle))
    old_by_key = {
        (row["environment"], row["MR"], row["algorithm"]): row
        for row in old_rows
    }
    if len(old_by_key) != len(old_rows):
        raise ValueError("Existing CSV contains duplicate environment/MR/algorithm rows")

    stamp = re.search(r"_(\d{8}_\d{6}_\d{6})$", csv_path.parent.name)
    if stamp is None:
        raise ValueError("Cannot infer the original report timestamp from its folder name")
    cutoff = datetime.strptime(stamp.group(1), "%Y%m%d_%H%M%S_%f")
    old_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    old_counts = old_metadata.get("completion_counts", {})
    compare_fields = (
        "completed_runs", "NETP_total", "NETP_mean_per_run",
        "successful_runs_for_TFF_IFF", "TFF_mean_seconds_success_only",
        "IFF_mean_candidates_success_only",
    )

    def verify_existing(key: tuple[str, str, str], old: dict[str, str],
                        fresh: dict[str, Any]) -> None:
        for field in compare_fields:
            old_value = old.get(field, "")
            new_value = fresh.get(field)
            if old_value == "" and new_value is None:
                continue
            if new_value is None or not math.isclose(
                    float(old_value), float(new_value), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Existing {field} differs from current source for {key}; refusing to update")

    cpu_by_key: dict[tuple[str, str, str], tuple[float | None, float | None]] = {}
    package_path = (ROOT / "search_four_env_data_package" / "summary" /
                    "by_environment.csv")
    package_methods = {"SA-TCG": "SA-TCG", "GlobalRandom": "Random",
                       "SimpleGA": "SimpleGA"}
    package_environments = {"CartPole", "FetchReachDense", "LunarLander",
                            "HalfCheetah"}
    with package_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for package_row in csv.DictReader(handle):
            environment = package_row["environment"]
            if environment not in package_environments:
                continue
            method = package_methods[package_row["method"]]
            key = (environment, package_row["relation"], method)
            old = old_by_key.get(key)
            if old is None:
                raise ValueError(f"Four-environment CPU package has an unexpected row: {key}")
            fresh = {
                "completed_runs": float(package_row["runs"]),
                "NETP_total": float(package_row["successes"]),
                "NETP_mean_per_run": float(package_row["success_rate"]),
                "successful_runs_for_TFF_IFF": float(package_row["successes"]),
                "TFF_mean_seconds_success_only": (
                    float(package_row["TFF_seconds_mean_successes"])
                    if package_row["TFF_seconds_mean_successes"] else None),
                "IFF_mean_candidates_success_only": (
                    float(package_row["IFF_mean_successes"])
                    if package_row["IFF_mean_successes"] else None),
            }
            verify_existing(key, old, fresh)
            cpu_by_key[key] = (
                float(package_row["CPU_seconds_mean_all"]),
                float(package_row["CPU_seconds_per_effective_pair"])
                if package_row["CPU_seconds_per_effective_pair"] else None,
            )

    if len(cpu_by_key) != len(package_environments) * len(RELATIONS) * len(METHODS):
        raise ValueError("Four-environment CPU package is incomplete")

    raw_environments = ("BipedalWalker", "Highway-Parking")
    raw_rows, raw_metadata, _ = summarize(
        completion_cutoff=cutoff, environments=raw_environments)
    raw_by_key = {
        (row["environment"], row["MR"], row["algorithm"]): row
        for row in raw_rows
    }
    for group, old_count in old_counts.items():
        if not group.startswith(raw_environments):
            continue
        fresh_count = raw_metadata["completion_counts"].get(group)
        if (fresh_count is None
                or int(old_count.get("complete_result_files", -1))
                != int(fresh_count.get("complete_result_files", -2))):
            raise ValueError(f"Complete-run count differs from the original summary for {group}; refusing to update")
    for key, old in old_by_key.items():
        if key[0] not in raw_environments:
            continue
        fresh = raw_by_key.get(key)
        if fresh is None:
            raise ValueError(f"Current raw source lacks original summary row {key}")
        verify_existing(key, old, fresh)
        cpu_by_key[key] = (fresh["CPU_seconds_mean_all"],
                           fresh["CPU_seconds_per_effective_pair"])

    if set(old_by_key) != set(cpu_by_key):
        raise ValueError("CPU source rows do not cover every existing summary row")
    for key, old in old_by_key.items():
        cpu_mean, cpu_per_pair = cpu_by_key[key]
        old["CPU_seconds_mean_all"] = (
            "" if cpu_mean is None else format(cpu_mean, ".12g"))
        old["CPU_seconds_per_effective_pair"] = (
            "" if cpu_per_pair is None else format(cpu_per_pair, ".12g"))

    fields = list(old_rows[0])
    for field in ("CPU_seconds_mean_all", "CPU_seconds_per_effective_pair"):
        if field not in fields:
            fields.append(field)
    temp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(old_rows)
    os.replace(temp_path, csv_path)

    old_metadata["CPU_seconds_mean_all_definition"] = (
        "arithmetic mean of process_cpu_seconds over all completed result files, including unsuccessful searches")
    old_metadata["CPU_seconds_per_effective_pair_definition"] = (
        "sum of process_cpu_seconds over all completed result files divided by total NETP_contribution; unsuccessful searches remain in the CPU numerator")
    metadata_path.write_text(json.dumps(old_metadata, indent=2), encoding="utf-8")
    print(f"UPDATED {csv_path}")
    print("Added CPU_seconds_mean_all and CPU_seconds_per_effective_pair after verifying existing NETP/TFF/IFF values.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--augment-existing-csv", type=Path)
    args = parser.parse_args()
    if args.augment_existing_csv is not None:
        augment_existing_csv(args.augment_existing_csv)
        return

    rows, metadata, groups = summarize()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / f"search_six_env_by_environment_mr_metrics_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "environment_mr_metrics.csv").open(
            "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"REPORT {output}")
    for environment in ENVIRONMENTS:
        print(environment, end=" | ")
        print("; ".join(
            f"{method}: {metadata['completion_counts'][f'{environment}/{method}']['complete_result_files']} completed"
            for method in METHODS
        ))
    print("POOLED FIVE COMPLETE ENVIRONMENTS; RMST Kaplan-Meier to each pooled group's max observed time")
    for relation in RELATIONS:
        for method in METHODS:
            pooled = [record for (env, mr, alg), records in groups.items()
                      if env != "BipedalWalker" and mr == relation and alg == method
                      for record in records]
            if pooled:
                penalized_iff = mean(
                    record["iff"] if record["found"] else 1000
                    for record in pooled
                )
                print(f"{relation} {method}: n={len(pooled)}, "
                      f"NETP={sum(record['netp'] for record in pooled)}, "
                      f"RMST={km_rmst(pooled):.3f}, "
                      f"IFF_penalized={penalized_iff:.2f}")


if __name__ == "__main__":
    main()
