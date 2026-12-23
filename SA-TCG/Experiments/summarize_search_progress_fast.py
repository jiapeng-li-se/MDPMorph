from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENVIRONMENTS = (
    "CartPole", "LunarLander", "BipedalWalker",
    "Highway-Parking", "HalfCheetah", "FetchReachDense",
)
METHODS = {
    "Random": "random_baseline",
    "SimpleGA": "simple_ga",
    "SA-TCG": "sa_tcg",
}
RELATIONS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5")


def result_paths(base: Path):
    if not base.is_dir():
        return
    for mutant in os.scandir(base):
        if not mutant.is_dir():
            continue
        for relation in os.scandir(mutant.path):
            if not relation.is_dir():
                continue
            for run in os.scandir(relation.path):
                if run.is_dir():
                    path = Path(run.path) / "result.json"
                    if path.is_file():
                        yield path


def read_result(item):
    environment, method, path = item
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return {
        "environment": environment,
        "method": method,
        "relation": payload.get("relation", path.parents[1].name),
        "found": bool(payload.get("found", False)),
        "tff": payload.get("TFF_seconds"),
        "iff": payload.get("IFF_candidate_pairs"),
        "elapsed": payload.get("elapsed_seconds"),
        "mtime": path.stat().st_mtime,
    }


def summarize(rows):
    completed = len(rows)
    successful_rows = [row for row in rows if row["found"]]
    elapsed = [float(row["elapsed"]) for row in rows if row["elapsed"] is not None]
    tff = [float(row["tff"]) for row in successful_rows if row["tff"] is not None]
    iff = [float(row["iff"]) for row in successful_rows if row["iff"] is not None]
    return {
        "completed": completed,
        "successful": len(successful_rows),
        "success_rate": len(successful_rows) / completed if completed else None,
        "mean_TFF_seconds_successes": statistics.mean(tff) if tff else None,
        "median_TFF_seconds_successes": statistics.median(tff) if tff else None,
        "mean_IFF_successes": statistics.mean(iff) if iff else None,
        "median_IFF_successes": statistics.median(iff) if iff else None,
        "mean_elapsed_seconds_all": statistics.mean(elapsed) if elapsed else None,
        "latest_result": (
            datetime.fromtimestamp(max(row["mtime"] for row in rows)).isoformat(timespec="seconds")
            if rows else None
        ),
    }


def main():
    work = []
    for environment in ENVIRONMENTS:
        for method, directory in METHODS.items():
            base = ROOT / environment / directory / "output_budget200_stratified24" / "data"
            work.extend((environment, method, path) for path in result_paths(base))

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = [row for row in pool.map(read_result, work, chunksize=32) if row is not None]

    by_combo = defaultdict(list)
    by_method_relation = defaultdict(list)
    balanced_method_relation = defaultdict(list)
    by_method = defaultdict(list)
    for row in rows:
        by_combo[(row["environment"], row["method"])].append(row)
        by_method_relation[(row["method"], row["relation"])].append(row)
        if row["environment"] in {"CartPole", "LunarLander", "FetchReachDense"}:
            balanced_method_relation[(row["method"], row["relation"])].append(row)
        by_method[row["method"]].append(row)

    output = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_completed": len(rows),
        "total_target": 38880,
        "by_environment_method": {
            f"{environment}/{method}": summarize(by_combo[(environment, method)])
            for environment in ENVIRONMENTS for method in METHODS
        },
        "by_method": {method: summarize(by_method[method]) for method in METHODS},
        "by_method_relation": {
            method: {
                relation: summarize(by_method_relation[(method, relation)])
                for relation in RELATIONS
            }
            for method in METHODS
        },
        "balanced_complete_environments": [
            "CartPole", "LunarLander", "FetchReachDense"
        ],
        "balanced_by_method_relation": {
            method: {
                relation: summarize(balanced_method_relation[(method, relation)])
                for relation in RELATIONS
            }
            for method in METHODS
        },
    }
    path = ROOT / "search_progress_fast_current.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
