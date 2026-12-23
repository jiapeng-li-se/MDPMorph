"""Read-only MR-wise comparison of the completed four-environment search runs.

Reads only the beginning and end of each result.json to avoid loading the
per-candidate search history. Does not launch any search jobs.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ("CartPole", "FetchReachDense", "LunarLander", "HalfCheetah")
METHODS = {"SA-TCG": "sa_tcg", "GlobalRandom": "global_random",
           "SimpleGA": "simple_ga"}
RELATIONS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2",
             "MR3.3", "MR4", "MR5")
BUDGET = 1000
MUTANTS_PER_RELATION = 120
OUTPUT = ROOT / "search_four_env_mr_comparison"


def field(blob: bytes, name: str) -> bytes | None:
    match = re.search(rb'"' + name.encode("ascii") + rb'"\s*:\s*'
                      rb'(null|true|false|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)',
                      blob)
    return match.group(1) if match else None


def parse(path: Path) -> dict:
    with path.open("rb") as handle:
        head = handle.read(2048)
        size = handle.seek(0, 2)
        handle.seek(max(0, size - 16384))
        tail = handle.read()
    found_raw = field(head, "found")
    tff_raw = field(tail, "TFF_seconds")
    iff_raw = field(tail, "IFF_candidate_pairs")
    resource_pos = tail.rfind(b'"resource_usage": {')
    if resource_pos < 0:
        raise ValueError(f"No resource_usage in {path}")
    cpu_raw = field(tail[resource_pos:], "process_cpu_seconds")
    if found_raw not in (b"true", b"false") or cpu_raw in (None, b"null"):
        raise ValueError(f"Missing outcome or process CPU time in {path}")
    found = found_raw == b"true"
    if found and (tff_raw in (None, b"null") or iff_raw in (None, b"null")):
        raise ValueError(f"Successful run lacks TFF or IFF in {path}")
    return {"found": found,
            "tff": float(tff_raw) if found else None,
            "iff": int(iff_raw) if found else None,
            "cpu": float(cpu_raw)}


def load() -> dict:
    data = {}
    for environment in ENVIRONMENTS:
        data[environment] = {}
        for method, directory in METHODS.items():
            base = (ROOT / environment / f"{directory}_budget1000_once_all120"
                    / "output_budget1000_once_all120" / "data")
            rows = {}
            paths = list(base.glob("*/*/run_*/result.json"))
            with ThreadPoolExecutor(max_workers=4) as pool:
                parsed = pool.map(parse, paths)
                entries = zip(paths, parsed)
                for path, record in entries:
                    mutant = path.parents[2].name
                    relation = path.parents[1].name
                    key = (mutant, relation)
                    if key in rows:
                        raise ValueError(f"Duplicate {environment}/{method}/{key}")
                    rows[key] = record
            for relation in RELATIONS:
                actual = sum(key[1] == relation for key in rows)
                if actual != MUTANTS_PER_RELATION:
                    raise ValueError(f"Incomplete {environment}/{method}/{relation}: "
                                     f"{actual}/{MUTANTS_PER_RELATION}")
            data[environment][method] = rows
            print(f"READ {environment} {method}: {len(rows)}", flush=True)
        baseline_keys = set(data[environment]["SA-TCG"])
        for method in METHODS:
            if set(data[environment][method]) != baseline_keys:
                raise ValueError(f"Task keys differ in {environment}/{method}")
    return data


def avg(values):
    return mean(values) if values else None


def summarize(data: dict) -> tuple[list[dict], list[dict], list[dict]]:
    by_environment = []
    macro = []
    paired = []
    for relation in RELATIONS:
        for environment in ENVIRONMENTS:
            keys = sorted(k for k in data[environment]["SA-TCG"]
                          if k[1] == relation)
            for method in METHODS:
                records = [data[environment][method][key] for key in keys]
                successes = [r for r in records if r["found"]]
                by_environment.append({
                    "relation": relation, "environment": environment,
                    "method": method, "runs": len(records),
                    "successes": len(successes),
                    "success_rate": len(successes) / len(records),
                    "TFF_seconds_mean_successes": avg([r["tff"] for r in successes]),
                    "IFF_mean_successes": avg([r["iff"] for r in successes]),
                    "IFF_penalized_mean": avg([r["iff"] if r["found"] else BUDGET
                                                for r in records]),
                    "CPU_seconds_mean_all": avg([r["cpu"] for r in records]),
                    "CPU_seconds_per_effective_pair": (sum(r["cpu"] for r in records)
                                                       / len(successes)
                                                       if successes else None),
                })
        for method in METHODS:
            env_rows = [r for r in by_environment
                        if r["relation"] == relation and r["method"] == method]
            macro.append({
                "relation": relation, "method": method,
                "environments": len(env_rows),
                "runs": sum(r["runs"] for r in env_rows),
                "successes": sum(r["successes"] for r in env_rows),
                "success_rate": avg([r["success_rate"] for r in env_rows]),
                "TFF_seconds_macro_successes": avg([
                    r["TFF_seconds_mean_successes"] for r in env_rows
                    if r["TFF_seconds_mean_successes"] is not None]),
                "IFF_macro_successes": avg([
                    r["IFF_mean_successes"] for r in env_rows
                    if r["IFF_mean_successes"] is not None]),
                "environments_with_successes": sum(r["successes"] > 0
                                                   for r in env_rows),
                "IFF_penalized_macro": avg([r["IFF_penalized_mean"]
                                            for r in env_rows]),
                "CPU_seconds_macro_all": avg([r["CPU_seconds_mean_all"]
                                              for r in env_rows]),
                "CPU_seconds_per_effective_pair_pooled": (
                    sum(r["CPU_seconds_mean_all"] * r["runs"] for r in env_rows)
                    / sum(r["successes"] for r in env_rows)
                    if sum(r["successes"] for r in env_rows) else None),
            })
        for baseline in ("GlobalRandom", "SimpleGA"):
            sa = next(r for r in macro if r["relation"] == relation
                      and r["method"] == "SA-TCG")
            other = next(r for r in macro if r["relation"] == relation
                         and r["method"] == baseline)
            common_sa_tff = []
            common_baseline_tff = []
            common_sa_iff = []
            common_baseline_iff = []
            for environment in ENVIRONMENTS:
                sa_rows = data[environment]["SA-TCG"]
                baseline_rows = data[environment][baseline]
                for key, a in sa_rows.items():
                    if key[1] != relation or not a["found"]:
                        continue
                    b = baseline_rows[key]
                    if b["found"]:
                        common_sa_tff.append(a["tff"])
                        common_baseline_tff.append(b["tff"])
                        common_sa_iff.append(a["iff"])
                        common_baseline_iff.append(b["iff"])
            paired.append({
                "relation": relation, "baseline": baseline,
                "SA_success_rate": sa["success_rate"],
                "baseline_success_rate": other["success_rate"],
                "success_difference_pp": 100 * (sa["success_rate"]
                                                - other["success_rate"]),
                "success_relative_change_percent": (
                    100 * (sa["success_rate"] / other["success_rate"] - 1)
                    if other["success_rate"] else None),
                "both_successful_pairs": len(common_sa_iff),
                "SA_TFF_seconds_paired_mean": avg(common_sa_tff),
                "baseline_TFF_seconds_paired_mean": avg(common_baseline_tff),
                "TFF_reduction_percent_on_both_successes": (
                    100 * (1 - avg(common_sa_tff) / avg(common_baseline_tff))
                    if common_baseline_tff and avg(common_baseline_tff) else None),
                "SA_IFF_paired_mean": avg(common_sa_iff),
                "baseline_IFF_paired_mean": avg(common_baseline_iff),
                "IFF_reduction_percent_on_both_successes": (
                    100 * (1 - avg(common_sa_iff) / avg(common_baseline_iff))
                    if common_baseline_iff and avg(common_baseline_iff) else None),
                "SA_CPU_seconds_macro_all": sa["CPU_seconds_macro_all"],
                "baseline_CPU_seconds_macro_all": other["CPU_seconds_macro_all"],
                "CPU_reduction_percent_all": (
                    100 * (1 - sa["CPU_seconds_macro_all"]
                           / other["CPU_seconds_macro_all"])
                    if other["CPU_seconds_macro_all"] else None),
            })
    return by_environment, macro, paired


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pooled_success_summary(by_environment: list[dict]) -> list[dict]:
    """Mean TFF/IFF over all successful runs, rather than equal env weights."""
    result = []
    for relation in RELATIONS:
        for method in METHODS:
            rows = [row for row in by_environment
                    if row["relation"] == relation and row["method"] == method]
            successes = sum(row["successes"] for row in rows)
            result.append({
                "relation": relation, "method": method,
                "runs": sum(row["runs"] for row in rows),
                "successes": successes,
                "TFF_seconds_pooled_successes": (
                    sum(row["successes"] * row["TFF_seconds_mean_successes"]
                        for row in rows if row["successes"]) / successes
                    if successes else None),
                "IFF_pooled_successes": (
                    sum(row["successes"] * row["IFF_mean_successes"]
                        for row in rows if row["successes"]) / successes
                    if successes else None),
            })
    return result


def main() -> None:
    data = load()
    by_environment, macro, paired = summarize(data)
    OUTPUT.mkdir(exist_ok=True)
    save_csv(OUTPUT / "by_environment.csv", by_environment)
    save_csv(OUTPUT / "mr_macro.csv", macro)
    save_csv(OUTPUT / "mr_pooled_successes.csv",
             pooled_success_summary(by_environment))
    save_csv(OUTPUT / "sa_improvements.csv", paired)
    metadata = {
        "environments": ENVIRONMENTS, "methods": list(METHODS),
        "mutants_per_environment_mr": MUTANTS_PER_RELATION,
        "candidate_pair_budget": BUDGET,
        "macro_definition": "unweighted average of four environment-level means",
        "pooled_definition": "mean over all successful runs across four environments",
        "TFF_IFF_definition": "successes only; paired improvements use tasks successful for both methods",
        "CPU_definition": "process CPU seconds per search, all successes and failures",
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2),
                                          encoding="utf-8")
    print(f"WROTE {OUTPUT}")


if __name__ == "__main__":
    main()
