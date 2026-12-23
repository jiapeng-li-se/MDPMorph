from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENVIRONMENTS = (
    "CartPole", "LunarLander", "BipedalWalker",
    "Highway-Parking", "HalfCheetah", "FetchReachDense",
)
METHODS = (
    ("Random", "random_baseline"),
    ("SimpleGA", "simple_ga"),
    ("SA-TCG", "sa_tcg"),
)
NUMBER = r"[-+0-9.eE]+"


def first_value(text: str, field: str):
    match = re.search(rf'"{re.escape(field)}"\s*:\s*({NUMBER}|null|true|false)', text)
    if not match:
        return None
    value = match.group(1)
    if value == "null":
        return None
    if value in {"true", "false"}:
        return value == "true"
    return float(value)


def last_value(text: str, field: str):
    matches = list(re.finditer(rf'"{re.escape(field)}"\s*:\s*({NUMBER})', text))
    return float(matches[-1].group(1)) if matches else None


def mean(values):
    return statistics.mean(values) if values else None


def median(values):
    return statistics.median(values) if values else None


def main() -> None:
    rows = []
    for environment in ENVIRONMENTS:
        for method, directory in METHODS:
            base = ROOT / environment / directory / "output_budget200_stratified24" / "data"
            files = list(base.glob("*/*/run_*/result.json")) if base.is_dir() else []
            found = 0
            tff = []
            iff = []
            elapsed = []
            mtimes = []
            by_mutant = Counter()
            by_relation = {}
            for path in files:
                text = path.read_text(encoding="utf-8")
                success = bool(first_value(text, "found"))
                found += int(success)
                tff_value = first_value(text, "TFF_seconds")
                iff_value = first_value(text, "IFF_candidate_pairs")
                elapsed_value = last_value(text, "elapsed_seconds")
                if tff_value is not None:
                    tff.append(tff_value)
                if iff_value is not None:
                    iff.append(iff_value)
                if elapsed_value is not None:
                    elapsed.append(elapsed_value)
                mtimes.append(path.stat().st_mtime)
                by_mutant[path.parents[2].name] += 1
                relation = path.parents[1].name
                relation_row = by_relation.setdefault(
                    relation, {"completed": 0, "successful": 0, "elapsed": []}
                )
                relation_row["completed"] += 1
                relation_row["successful"] += int(success)
                if elapsed_value is not None:
                    relation_row["elapsed"].append(elapsed_value)
            rows.append({
                "environment": environment,
                "method": method,
                "completed_searches": len(files),
                "target_searches": 2160,
                "progress": len(files) / 2160,
                "successful_searches": found,
                "success_rate": found / len(files) if files else None,
                "mean_TFF_seconds_successes": mean(tff),
                "median_TFF_seconds_successes": median(tff),
                "mean_IFF_successes": mean(iff),
                "median_IFF_successes": median(iff),
                "mean_elapsed_seconds_all": mean(elapsed),
                "sum_search_elapsed_hours": sum(elapsed) / 3600,
                "complete_mutant_batches": sum(value == 90 for value in by_mutant.values()),
                "partial_mutant_batches": sum(0 < value < 90 for value in by_mutant.values()),
                "earliest_result": datetime.fromtimestamp(min(mtimes)).isoformat(timespec="seconds") if mtimes else None,
                "latest_result": datetime.fromtimestamp(max(mtimes)).isoformat(timespec="seconds") if mtimes else None,
                "by_relation": {
                    relation: {
                        "completed": values["completed"],
                        "successful": values["successful"],
                        "success_rate": values["successful"] / values["completed"],
                        "mean_elapsed_seconds": mean(values["elapsed"]),
                    }
                    for relation, values in sorted(by_relation.items())
                },
            })

    aggregates = []
    for method, _ in METHODS:
        selected = [row for row in rows if row["method"] == method and row["completed_searches"]]
        completed = sum(row["completed_searches"] for row in selected)
        successes = sum(row["successful_searches"] for row in selected)
        aggregates.append({
            "method": method,
            "active_environment_results": len(selected),
            "completed_searches": completed,
            "successful_searches": successes,
            "success_rate": successes / completed if completed else None,
            "weighted_mean_TFF_seconds_successes": (
                sum(
                    row["mean_TFF_seconds_successes"] * row["successful_searches"]
                    for row in selected if row["mean_TFF_seconds_successes"] is not None
                ) / successes if successes else None
            ),
            "weighted_mean_IFF_successes": (
                sum(
                    row["mean_IFF_successes"] * row["successful_searches"]
                    for row in selected if row["mean_IFF_successes"] is not None
                ) / successes if successes else None
            ),
            "weighted_mean_elapsed_seconds": (
                sum(row["mean_elapsed_seconds_all"] * row["completed_searches"] for row in selected)
                / completed if completed else None
            ),
        })

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": "budget200_stratified24",
        "searches_per_environment_method": 2160,
        "total_target_searches": 38880,
        "rows": rows,
        "method_aggregates_current_wave": aggregates,
    }
    output = ROOT / "search_progress_current.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
