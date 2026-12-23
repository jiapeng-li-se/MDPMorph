"""Paired RQ5 summary of completed SA-TCG and SA-TCG* searches."""

from __future__ import annotations

import csv
import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean

from .setup_rq5_ablation import ENVIRONMENTS


RELATIONS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2",
             "MR3.3", "MR4", "MR5")
RUN_DIRECTORY = re.compile(r"^run_01_seed\d+$")


def source(env_root: Path, method: str, relation: str) -> Path:
    repeat = relation in {"MR4", "MR5"}
    if repeat:
        directory = "sa_tcg_rq5_mr45" if method == "SA-TCG" else "sa_star_rq5_mr45"
        return env_root / directory / "output" / "data"
    if method == "SA-TCG" and env_root.name != "BipedalWalker":
        return (env_root / "sa_tcg_budget1000_once_all120" /
                "output_budget1000_once_all120" / "data")
    directory = "sa_tcg_rq5_mr1to3" if method == "SA-TCG" else "sa_star_rq5_mr1to3"
    return env_root / directory / "output" / "data"


def load_rows(env_root: Path, method: str, relation: str) -> dict[str, dict]:
    base = source(env_root, method, relation)
    rows = {}
    for result in base.glob(f"*/{relation}/run_01_seed*/result.json"):
        if not RUN_DIRECTORY.fullmatch(result.parent.name):
            continue  # Exclude preserved *.incomplete_* directories.
        payload = json.loads(result.read_text(encoding="utf-8"))
        resources = payload.get("resource_usage", {})
        if (resources.get("schema_version") != 1
                or not isinstance(resources.get("workload"), dict)):
            continue  # Ignore truncated or legacy records without complete cost data.
        if payload.get("method") != method or payload.get("relation") != relation:
            raise ValueError(f"Wrong method/relation in {result}")
        if int(payload.get("budget_candidate_pairs", -1)) != 1000:
            raise ValueError(f"Wrong candidate budget in {result}")
        if not isinstance(payload.get("found"), bool):
            raise ValueError(f"Missing boolean outcome in {result}")
        path_seed = int(result.parent.name.rsplit("seed", 1)[1])
        if int(payload.get("seed", -1)) != path_seed:
            raise ValueError(f"Path/result seed mismatch in {result}")
        if int(payload.get("NETP_contribution", int(payload["found"]))) != int(
                payload["found"]):
            raise ValueError(f"NETP contribution/outcome mismatch in {result}")
        if payload["found"] and (
                payload.get("TFF_seconds") is None
                or payload.get("IFF_candidate_pairs") is None):
            raise ValueError(f"Successful search lacks TFF/IFF in {result}")
        if payload.get("resource_usage", {}).get("process_cpu_seconds") is None:
            raise ValueError(f"Missing process CPU time in {result}")
        executed = payload.get("executed_candidate_pairs")
        if not isinstance(executed, int) or not 1 <= executed <= 1000:
            raise ValueError(f"Invalid executed-pair count in {result}")
        workload_pairs = payload.get("resource_usage", {}).get(
            "workload", {}).get("candidate_pairs")
        if workload_pairs is not None and int(workload_pairs) != executed:
            raise ValueError(f"Inconsistent workload count in {result}")
        if payload["found"] and int(payload["IFF_candidate_pairs"]) != executed:
            raise ValueError(f"IFF does not match executed pairs in {result}")
        if not payload["found"] and executed != 1000:
            raise ValueError(f"Unsuccessful search stopped before budget in {result}")
        mutant = result.parents[2].name
        if mutant in rows:
            raise ValueError(f"Duplicate result for {mutant}: {result}")
        rows[mutant] = payload
    return rows


def summarize(left: list[dict], right: list[dict], environment: str,
              relation: str, expected_mutants: int = 120) -> dict:
    common = ["seed", "budget_candidate_pairs", "mr_config_sha256",
              "rules_sha256", "source_cases_sha256"]
    for a, b in zip(left, right):
        for field in common:
            if a.get(field) != b.get(field):
                raise ValueError(f"Unpaired {environment} {relation}: {field}")
        if a.get("model", {}).get("sha256") != b.get("model", {}).get("sha256"):
            raise ValueError(f"Unpaired {environment} {relation}: model SHA-256")
    result = {"environment": environment, "relation": relation,
              "paired_mutants": len(left), "expected_mutants": expected_mutants}
    for method, values in (("SA", left), ("SA_star", right)):
        found = [row for row in values if row["found"]]
        cpu = [row.get("resource_usage", {}).get("process_cpu_seconds")
               for row in values]
        if any(value is None for value in cpu):
            raise ValueError(f"CPU process time missing: {environment} {relation} {method}")
        result[f"{method}_NETP"] = len(found)
        result[f"{method}_success_rate"] = len(found) / len(values) if values else None
        # TFF/IFF are conditional on success; failed searches have no first failure.
        result[f"{method}_TFF_seconds_success_only"] = (
            mean(float(row["TFF_seconds"]) for row in found) if found else None)
        result[f"{method}_IFF_pairs_success_only"] = (
            mean(float(row["IFF_candidate_pairs"]) for row in found) if found else None)
        result[f"{method}_IFF_penalized_all"] = (
            mean(float(row["IFF_candidate_pairs"]) if row["found"] else 1000.0
                 for row in values) if values else None)
        result[f"{method}_CPU_seconds_per_effective_pair"] = (
            sum(float(value) for value in cpu) / len(found) if found else None)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    experiments = Path(__file__).resolve().parents[1]
    output = args.output_dir
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = experiments / "rq5_ablation_results" / f"run_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    records = []
    pooled = {relation: ([], []) for relation in RELATIONS}
    all_left, all_right = [], []
    for environment in ENVIRONMENTS:
        root = experiments / environment
        for relation in RELATIONS:
            sa = load_rows(root, "SA-TCG", relation)
            star = load_rows(root, "SA-TCG*", relation)
            paired = sorted(set(sa) & set(star))
            left = [sa[key] for key in paired]
            right = [star[key] for key in paired]
            row = summarize(left, right, environment, relation)
            pooled[relation][0].extend(left)
            pooled[relation][1].extend(right)
            all_left.extend(left)
            all_right.extend(right)
            row["SA_completed"] = len(sa)
            row["SA_star_completed"] = len(star)
            row["status"] = (
                "complete" if len(sa) == 120 and len(star) == 120
                and len(paired) == 120 else "incomplete"
            )
            records.append(row)
    with (output / "by_environment_mr.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    by_mr = [summarize(*pooled[relation], "six environments", relation, 720)
             for relation in RELATIONS]
    with (output / "by_mr.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(by_mr[0]))
        writer.writeheader()
        writer.writerows(by_mr)
    overall = summarize(all_left, all_right, "six environments", "all", 6480)
    (output / "overall.json").write_text(
        json.dumps(overall, indent=2), encoding="utf-8")
    complete_cells = sum(row["status"] == "complete" for row in records)
    coverage = {
        "output_dir": str(output),
        "complete_cells": complete_cells,
        "expected_cells": len(records),
        "paired_searches": sum(row["paired_mutants"] for row in records),
        "expected_paired_searches": len(records) * 120,
        "incomplete_cells": [
            {"environment": row["environment"],
             "relation": row["relation"],
             "SA_results": row["SA_completed"],
             "SA_star_results": row["SA_star_completed"],
             "paired": row["paired_mutants"]}
            for row in records if row["status"] != "complete"
        ],
        "complete": complete_cells == len(records),
    }
    (output / "coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8")
    print(json.dumps(coverage, indent=2))
    if args.require_complete and not coverage["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
