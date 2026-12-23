"""Summarize the isolated MR4/MR5 three-method rerun from comparison CSVs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean


ENVIRONMENTS = ("FetchReachDense", "CartPole", "LunarLander", "HalfCheetah")
RELATIONS = ("MR4", "MR5")
METHODS = ("SA-TCG", "Random", "SimpleGA")


def previous_original_fpr(experiments: Path, environment: str,
                          relation: str) -> tuple[float, str]:
    profile = experiments / environment / "mr_v2" / "profiles" / "repeatability"
    if environment == "CartPole":
        # The new CartPole MR5 threshold has no external original-agent run.
        # Its eight-suite internal validation was already computed from the
        # existing original-agent threshold-training data during rule fitting.
        path = profile / "rules_search_mr45" / "suite_rules.json"
        rule = json.loads(path.read_text(encoding="utf-8"))["rules"][relation]
        if not rule["active"]:
            raise ValueError(f"Rule is inactive: {environment}/{relation}")
        return float(rule["validation_suite_fpr"]), "existing_internal_original_split"
    path = profile / "output" / "original_validation" / "original_validation.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    matches = [item for item in payload["summary"] if item["relation"] == relation]
    if len(matches) != 1 or not matches[0]["active"]:
        raise ValueError(f"Original-agent rule is inactive: {environment}/{relation}")
    return float(matches[0]["suite_false_positive_rate"]), "previous_external_original_suites"


def report() -> Path:
    experiments = Path(__file__).resolve().parents[1]
    result = []
    for environment in ENVIRONMENTS:
        comparison = (experiments / environment /
                      "search_comparison_mr45_repeatability" / "runs.csv")
        with comparison.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for relation in RELATIONS:
            grouped = {method: [row for row in rows
                                if row["method"] == method and row["relation"] == relation]
                       for method in METHODS}
            keys = [set(row["mutant_id"] for row in grouped[method])
                    for method in METHODS]
            if any(len(grouped[method]) != 120 for method in METHODS) or not all(
                    key == keys[0] for key in keys):
                raise ValueError(f"Missing or unmatched results: {environment}/{relation}")
            fpr, fpr_scope = previous_original_fpr(experiments, environment, relation)
            for method in METHODS:
                selected = grouped[method]
                successful = [row for row in selected if int(row["found"])]
                successes = len(successful)
                total_iff = sum(int(row["IFF"]) for row in selected)
                total_elapsed = sum(float(row["elapsed"]) for row in selected)
                cpu_values = [row["cpu_seconds"] for row in selected]
                if any(not value for value in cpu_values):
                    raise ValueError(f"Missing CPU time: {environment}/{relation}/{method}")
                total_cpu = sum(float(value) for value in cpu_values)
                result.append({
                    "environment": environment,
                    "relation": relation,
                    "method": method,
                    "runs": len(selected),
                    "successes": successes,
                    "success_rate": successes / len(selected),
                    "TFF_seconds_mean_successes": (
                        mean(float(row["TFF"]) for row in successful)
                        if successes else ""),
                    "IFF_penalized_mean": total_iff / len(selected),
                    "candidate_pairs_per_success": (
                        total_iff / successes if successes else ""),
                    "wall_seconds_per_success": (
                        total_elapsed / successes if successes else ""),
                    "cpu_seconds_per_success": (
                        total_cpu / successes if successes else ""),
                    "original_suite_false_positive_rate": fpr,
                    "original_validation_scope": fpr_scope,
                    "original_fpr_exceeds_0_05": fpr > 0.05,
                })
    output = experiments / "search_mr45_repeatability_summary.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"WROTE {output} ({len(result)} rows)")
    return output


if __name__ == "__main__":
    report()
