"""Quick read-only comparison of completed Random, SimpleGA, and SA-TCG runs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean, median


METHOD_DIRS = {
    "Random": "random_baseline",
    "SimpleGA": "simple_ga",
    "SA-TCG": "sa_tcg",
}


def field(blob: bytes, name: str) -> str | None:
    match = re.search(rb'"' + name.encode() + rb'"\s*:\s*([^,}\r\n]+)', blob)
    return match.group(1).strip().decode("ascii") if match else None


def read_metrics(path: Path, budget: int) -> dict:
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(min(size, 8192))
        if size > 131072:
            handle.seek(size - 131072)
            tail = handle.read()
        else:
            tail = head if size <= 8192 else handle.read()
    blob = head + b"\n" + tail
    found_raw = field(blob, "found")
    iff_raw = field(blob, "IFF_candidate_pairs")
    tff_raw = field(blob, "TFF_seconds")
    elapsed_raw = field(blob, "elapsed_seconds")
    found = found_raw == "true"
    return {
        "found": found,
        "iff": int(float(iff_raw)) if iff_raw not in (None, "null") else budget,
        "tff": float(tff_raw) if tff_raw not in (None, "null") else None,
        "elapsed": float(elapsed_raw) if elapsed_raw not in (None, "null") else None,
    }


def load(root: Path, budget: int) -> dict[tuple[str, str, str], dict]:
    rows = {}
    for path in root.glob("data/*/*/run_*/result.json"):
        mutant = path.parents[2].name
        relation = path.parents[1].name
        run = path.parent.name.split("_seed", 1)[0]
        rows[(mutant, relation, run)] = read_metrics(path, budget)
    return rows


def summarize(rows: list[dict], budget: int) -> dict:
    successes = [row for row in rows if row["found"]]
    penalized = [row["iff"] if row["found"] else budget for row in rows]
    return {
        "runs": len(rows),
        "successes": len(successes),
        "success_rate": len(successes) / len(rows) if rows else None,
        "penalized_iff_mean": mean(penalized) if penalized else None,
        "penalized_iff_median": median(penalized) if penalized else None,
        "iff_mean_successes": mean(row["iff"] for row in successes) if successes else None,
        "tff_mean_successes": mean(row["tff"] for row in successes if row["tff"] is not None) if successes else None,
        "elapsed_mean_all": mean(row["elapsed"] for row in rows if row["elapsed"] is not None) if rows else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=Path, required=True)
    parser.add_argument("--environments", nargs="+", required=True)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {}
    for environment in args.environments:
        datasets = {}
        for method, dirname in METHOD_DIRS.items():
            root = args.experiments / environment / dirname / "output_budget200_stratified24"
            datasets[method] = load(root, args.budget) if root.exists() else {}
        common = set.intersection(*(set(dataset) for dataset in datasets.values()))
        env_report = {
            "available": {method: len(data) for method, data in datasets.items()},
            "common_paired_runs": len(common),
            "overall": {
                method: summarize([data[key] for key in common], args.budget)
                for method, data in datasets.items()
            },
            "by_mr": {},
        }
        relations = sorted({key[1] for key in common})
        for relation in relations:
            keys = [key for key in common if key[1] == relation]
            env_report["by_mr"][relation] = {
                method: summarize([data[key] for key in keys], args.budget)
                for method, data in datasets.items()
            }
        report[environment] = env_report
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
