"""Report progress and fair, paired partial metrics for the budget-1000 run."""

from __future__ import annotations

import json
import msvcrt
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = (
    "FetchReachDense", "CartPole", "LunarLander", "HalfCheetah",
    "Highway-Parking",
)
METHODS = {
    "SA-TCG": "sa_tcg_budget1000_once_all120",
    "GlobalRandom": "global_random_budget1000_once_all120",
    "SimpleGA": "simple_ga_budget1000_once_all120",
}
BUDGET = 1000
EXPECTED_PER_METHOD_ENVIRONMENT = 120 * 9


def mean(values):
    return sum(values) / len(values)


def read_method(environment: str, directory: str):
    root = (ROOT / environment / directory /
            "output_budget1000_once_all120" / "data")
    rows = {}
    for path in root.glob("*/*/run_*/result.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        mutant = path.parents[2].name
        relation = path.parents[1].name
        run = path.parent.name.split("_seed", 1)[0]
        rows[(environment, mutant, relation, run)] = payload
    return rows


def output_is_active(environment: str, directory: str):
    lock = (ROOT / environment / directory /
            "output_budget1000_once_all120" / ".batch_pipeline.lock")
    if not lock.exists():
        return False
    with lock.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        else:
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return False


def metrics(rows):
    found = [row for row in rows if bool(row.get("found"))]
    penalized_iff = [
        int(row.get("IFF_candidate_pairs") or BUDGET)
        if row.get("found") else BUDGET
        for row in rows
    ]
    successful_iff = [int(row["IFF_candidate_pairs"]) for row in found]
    successful_tff = [float(row["TFF_seconds"]) for row in found]
    elapsed = [float(row["elapsed_seconds"]) for row in rows]
    cpu = [float(row["resource_usage"]["process_cpu_seconds"])
           for row in rows
           if row.get("resource_usage", {}).get("process_cpu_seconds") is not None]
    return {
        "paired_runs": len(rows),
        "successes": len(found),
        "success_rate": len(found) / len(rows) if rows else None,
        "IFF_penalized_mean": mean(penalized_iff) if rows else None,
        "IFF_penalized_median": median(penalized_iff) if rows else None,
        "IFF_mean_successes": mean(successful_iff) if successful_iff else None,
        "TFF_seconds_mean_successes": mean(successful_tff) if successful_tff else None,
        "elapsed_seconds_mean_all": mean(elapsed) if elapsed else None,
        "process_cpu_seconds_mean_all": mean(cpu) if cpu else None,
    }


def main():
    data = {
        environment: {
            method: read_method(environment, directory)
            for method, directory in METHODS.items()
        }
        for environment in ENVIRONMENTS
    }
    progress = []
    for environment in ENVIRONMENTS:
        for method in METHODS:
            count = len(data[environment][method])
            progress.append({
                "environment": environment,
                "method": method,
                "completed": count,
                "expected": EXPECTED_PER_METHOD_ENVIRONMENT,
                "completion_rate": count / EXPECTED_PER_METHOD_ENVIRONMENT,
                "active_output_lock": output_is_active(
                    environment, METHODS[method]),
            })

    paired_by_environment = {}
    all_common = set()
    for environment in ENVIRONMENTS:
        common = set.intersection(*(
            set(data[environment][method]) for method in METHODS
        ))
        if common:
            all_common.update(common)
            paired_by_environment[environment] = {
                "common_keys": len(common),
                "metrics": {
                    method: metrics([data[environment][method][key]
                                     for key in sorted(common)])
                    for method in METHODS
                },
            }

    overall = {
        method: metrics([
            data[key[0]][method][key] for key in sorted(all_common)
        ])
        for method in METHODS
    }
    report = {
        "scope": "partial paired intersection only",
        "budget": BUDGET,
        "progress": progress,
        "paired_by_environment": paired_by_environment,
        "paired_overall": overall,
    }
    target = ROOT / "search_partial_budget1000_once_all120.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
