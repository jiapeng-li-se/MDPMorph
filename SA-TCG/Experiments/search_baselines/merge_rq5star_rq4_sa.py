"""Merge run-level RQ4 SA-TCG rows with RQ5 SA-TCG* result records.

The output is analysis-friendly and preserves source paths. Detailed per-step
histories remain in the original result.json files and are not duplicated.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


EXPERIMENTS = Path(__file__).resolve().parents[1]
RQ4_CSV = EXPERIMENTS / "RQ4_result" / "rq4_run_level_records.csv"
ENVS = ("CartPole", "LunarLander", "BipedalWalker", "Highway-Parking",
        "HalfCheetah", "FetchReachDense")
MRS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2",
       "MR3.3", "MR4", "MR5")
RUN_RE = re.compile(r"^run_01_seed\d+$")
EXTRA_COLUMNS = ("source_experiment", "source_result_path")


def star_root(env: str, mr: str) -> Path:
    folder = "sa_star_rq5_mr45" if mr in {"MR4", "MR5"} else "sa_star_rq5_mr1to3"
    return EXPERIMENTS / env / folder / "output" / "data"


def as_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def read_star(path: Path, env: str, mr: str) -> tuple[dict, bool]:
    p = json.loads(path.read_text(encoding="utf-8"))
    if p.get("method") != "SA-TCG*" or p.get("environment") != env or p.get("relation") != mr:
        raise ValueError(f"Method/environment/MR mismatch: {path}")
    marker_path = path.with_name("completion.json")
    marker_ok = False
    if marker_path.is_file():
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        stat = path.stat()
        marker_ok = (int(marker.get("result_size_bytes", -1)) == stat.st_size
                     and int(marker.get("result_mtime_ns", -1)) == stat.st_mtime_ns
                     and int(marker.get("seed", -1)) == int(p.get("seed", -2))
                     and int(marker.get("budget_candidate_pairs", -1)) == int(
                         p.get("budget_candidate_pairs", -2)))
    resource = p.get("resource_usage", {})
    workload = resource.get("workload", {})
    normalized = resource.get("normalized_resource_cost", {})
    params = p.get("parameters", {})
    profile = ("rq5_ablation_mr45" if mr in {"MR4", "MR5"}
               else "rq5_ablation_mr1to3")
    row = {
        "profile": profile,
        "environment": env,
        "MR": mr,
        "algorithm": "SA-TCG*",
        "mutant_id": path.parents[2].name,
        "run_id": path.parent.name,
        "record_status": "complete_validated" if marker_ok else "result_without_matching_completion_marker",
        "found": p.get("found"),
        "seed": p.get("seed"),
        "candidate_budget": p.get("budget_candidate_pairs"),
        "candidate_index": p.get("candidate_index"),
        "evaluations": p.get("evaluations"),
        "accepted_moves": p.get("accepted_moves"),
        "first_failure_evaluation": p.get("first_failure_evaluation"),
        "NETP_contribution": p.get("NETP_contribution"),
        "TFF_seconds": p.get("TFF_seconds"),
        "IFF_candidate_pairs": p.get("IFF_candidate_pairs"),
        "executed_candidate_pairs": p.get("executed_candidate_pairs"),
        "elapsed_seconds": p.get("elapsed_seconds"),
        "process_cpu_seconds": resource.get("process_cpu_seconds"),
        "cpu_seconds_per_effective_pair": normalized.get("cpu_seconds_per_effective_pair"),
        "peak_rss_mib": resource.get("peak_rss_mib"),
        "agent_environment_rollouts": workload.get("agent_environment_rollouts"),
        "rollout_environment_steps": workload.get("rollout_environment_steps"),
        "policy_inference_calls": workload.get("policy_inference_calls"),
        "successful_case_id": p.get("successful_case_id"),
        "successful_case_index": p.get("successful_case_index"),
        "successful_raw_score": p.get("successful_raw_score"),
        "pair_threshold": p.get("pair_threshold"),
        "comparison": p.get("comparison"),
        "protocol": p.get("protocol"),
        "parameters_json": as_json(params),
        "mr_config_sha256": p.get("mr_config_sha256"),
        "rules_sha256": p.get("rules_sha256"),
        "source_cases_sha256": p.get("source_cases_sha256"),
        "source_result_path": str(path.relative_to(EXPERIMENTS)),
        "source_experiment": "RQ5_ablation",
    }
    return row, marker_ok


def main() -> None:
    with RQ4_CSV.open(encoding="utf-8-sig", newline="") as f:
        rq4_all = list(csv.DictReader(f))
    if not rq4_all:
        raise ValueError(f"No rows in {RQ4_CSV}")
    columns = list(rq4_all[0].keys())
    for c in EXTRA_COLUMNS:
        if c not in columns:
            columns.append(c)
    rows = []
    rq4 = [r.copy() for r in rq4_all if r.get("algorithm") == "SA-TCG"]
    for r in rq4:
        r["source_experiment"] = "RQ4"
        # Preserve the RQ4 CSV's relative source path without altering it.
        rows.append(r)

    star_counts = Counter()
    star_status = Counter()
    for env in ENVS:
        for mr in MRS:
            base = star_root(env, mr)
            for path in base.glob(f"*/{mr}/run_01_seed*/result.json"):
                if not RUN_RE.fullmatch(path.parent.name):
                    continue  # Exclude preserved .incomplete_* directories.
                row, marker_ok = read_star(path, env, mr)
                rows.append(row)
                star_counts[(env, mr)] += 1
                star_status[row["record_status"]] += 1

    out = EXPERIMENTS / "RQ4_result" / f"merged_sa_tcg_rq4_and_sa_star_rq5_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    rows.sort(key=lambda r: (r.get("source_experiment", ""), r.get("profile", ""),
                             r.get("environment", ""), r.get("MR", ""),
                             r.get("mutant_id", ""), r.get("run_id", "")))
    with (out / "sa_tcg_and_sa_star_run_level_records.csv").open(
            "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    rq4_status = Counter(r.get("record_status", "") for r in rq4)
    rq4_profiles = Counter(r.get("profile", "") for r in rq4)
    manifest = {
        "output_csv": "sa_tcg_and_sa_star_run_level_records.csv",
        "rq4_source": str(RQ4_CSV),
        "rq4_sa_tcg_rows_included": len(rq4),
        "rq4_record_status_counts": dict(rq4_status),
        "rq4_profile_counts": dict(rq4_profiles),
        "rq5_sa_tcg_star_rows_included": sum(star_counts.values()),
        "rq5_star_record_status_counts": dict(star_status),
        "rq5_star_environment_mr_counts": {
            f"{env}/{mr}": n for (env, mr), n in sorted(star_counts.items())
        },
        "total_rows": len(rows),
        "columns": columns,
        "note": (
            "Run-level metrics are normalized to the RQ4 CSV schema. RQ4 rows are copied "
            "from the supplied CSV. RQ5 SA-TCG* rows are read from result.json; detailed "
            "per-candidate history arrays are not duplicated. source_result_path points "
            "to each original result record. RQ4 profiles and statuses are retained; "
            "RQ5 profiles are labeled rq5_ablation_mr1to3 or rq5_ablation_mr45."
        ),
        "output_dir": str(out),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "README.txt").write_text(
        "Integrated run-level records for RQ4 SA-TCG and RQ5 SA-TCG*.\n"
        "Main file: sa_tcg_and_sa_star_run_level_records.csv\n"
        "The source_experiment column separates RQ4 from the RQ5 ablation. The algorithm "
        "column identifies SA-TCG vs SA-TCG*. RQ4 profiles/statuses are preserved.\n"
        "Detailed per-candidate histories are not copied into the CSV; use source_result_path "
        "to access the original result.json file. See manifest.json for row counts and provenance.\n",
        encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
