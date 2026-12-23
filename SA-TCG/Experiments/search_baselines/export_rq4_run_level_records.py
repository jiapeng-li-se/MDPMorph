"""Export validated RQ4 run-level records beside the merged metrics CSV."""

import csv
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "search_six_env_by_environment_mr_metrics_20261203_105622_368339"
ENVIRONMENTS = (
    "CartPole", "LunarLander", "BipedalWalker", "Highway-Parking",
    "HalfCheetah", "FetchReachDense",
)
METHODS = {
    "SA-TCG": "sa_tcg_budget1000_once_all120",
    "Random": "global_random_budget1000_once_all120",
    "SimpleGA": "simple_ga_budget1000_once_all120",
}
REPEAT_METHODS = {
    "SA-TCG": "sa_tcg_budget1000_once_all120_mr45_repeatability",
    "Random": "global_random_budget1000_once_all120_mr45_repeatability",
    "SimpleGA": "simple_ga_budget1000_once_all120_mr45_repeatability",
}
RELATIONS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5")
REPEAT_RELATIONS = ("MR4", "MR5")
SCHEMA = [
    "profile", "environment", "MR", "algorithm", "mutant_id", "run_id",
    "record_status", "found", "seed", "candidate_budget", "candidate_index",
    "evaluations", "accepted_moves", "first_failure_evaluation",
    "NETP_contribution", "TFF_seconds", "IFF_candidate_pairs",
    "executed_candidate_pairs", "elapsed_seconds", "process_cpu_seconds",
    "cpu_seconds_per_effective_pair", "peak_rss_mib", "agent_environment_rollouts",
    "rollout_environment_steps", "policy_inference_calls", "successful_case_id",
    "successful_case_index", "successful_raw_score", "pair_threshold", "comparison",
    "protocol", "parameters_json", "mr_config_sha256", "rules_sha256",
    "source_cases_sha256", "source_result_path",
]
SCALAR_RE = re.compile(rb'"([^"\\]+)"\s*:\s*(null|true|false|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')
STRING_RE = re.compile(rb'"([^"\\]+)"\s*:\s*"((?:\\.|[^"\\])*)"')


def scalar(value):
    if isinstance(value, (dict, list)):
        return ""
    if value is None:
        return ""
    return value


def unescape_json_string(raw):
    value = raw.decode("utf-8", errors="replace")
    return (value.replace(r'\"', '"').replace(r'\\', '\\')
            .replace(r'\n', '\n').replace(r'\r', '\r').replace(r'\t', '\t'))


def read_record(path, profile, environment, algorithm):
    row = {key: "" for key in SCHEMA}
    row.update({"profile": profile, "environment": environment,
                "algorithm": algorithm, "MR": path.parent.parent.name,
                "mutant_id": path.parent.parent.parent.name,
                "run_id": path.parent.name,
                "source_result_path": str(path.relative_to(ROOT))})
    try:
        stat = path.stat()
        with path.open("rb") as handle:
            head = handle.read(8192)
            handle.seek(max(0, stat.st_size - 32768))
            tail = handle.read()
        blobs = head + b"\n" + tail
        scalar_values = {k.decode("ascii"): v.decode("ascii") for k, v in SCALAR_RE.findall(blobs)}
        string_values = {k.decode("ascii"): unescape_json_string(v)
                         for k, v in STRING_RE.findall(blobs)}
        parameter_match = re.search(rb'"parameters"\s*:\s*(\{[^{}]*\})', head)
        parameter_text = parameter_match.group(1).decode("utf-8") if parameter_match else ""
        if parameter_text:
            parameter_text = json.dumps(json.loads(parameter_text), ensure_ascii=False, sort_keys=True)
    except Exception:
        row["record_status"] = "unreadable_result"
        return row

    marker_path = path.with_name("completion.json")
    marker_ok = False
    if marker_path.is_file():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            marker_ok = (int(marker.get("result_size_bytes", -1)) == stat.st_size
                         and int(marker.get("result_mtime_ns", -1)) == stat.st_mtime_ns)
        except Exception:
            marker_ok = False
    row["record_status"] = "complete_validated" if marker_ok else "result_without_matching_completion_marker"

    fields = {
        "found": "found", "seed": "seed", "candidate_budget": "budget_candidate_pairs",
        "candidate_index": "candidate_index", "evaluations": "evaluations",
        "accepted_moves": "accepted_moves", "first_failure_evaluation": "first_failure_evaluation",
        "NETP_contribution": "NETP_contribution", "TFF_seconds": "TFF_seconds",
        "IFF_candidate_pairs": "IFF_candidate_pairs", "executed_candidate_pairs": "executed_candidate_pairs",
        "elapsed_seconds": "elapsed_seconds", "successful_case_id": "successful_case_id",
        "successful_case_index": "successful_case_index", "successful_raw_score": "successful_raw_score",
        "pair_threshold": "pair_threshold", "comparison": "comparison", "protocol": "protocol",
        "mr_config_sha256": "mr_config_sha256", "rules_sha256": "rules_sha256",
        "source_cases_sha256": "source_cases_sha256",
    }
    for output, source in fields.items():
        row[output] = scalar(scalar_values.get(source))
    for key in ("method", "environment", "relation", "successful_case_id", "comparison", "protocol",
                "mr_config_sha256", "rules_sha256", "source_cases_sha256"):
        if key in string_values:
            dest = {"method": "algorithm", "relation": "MR"}.get(key, key)
            row[dest] = string_values[key]
    row["parameters_json"] = parameter_text
    row["process_cpu_seconds"] = scalar_values.get("process_cpu_seconds", "")
    row["cpu_seconds_per_effective_pair"] = scalar_values.get("cpu_seconds_per_effective_pair", "")
    row["peak_rss_mib"] = scalar_values.get("peak_rss_mib", "")
    for key in ("agent_environment_rollouts", "rollout_environment_steps", "policy_inference_calls"):
        row[key] = scalar_values.get(key, "")
    for key in ("found", "NETP_contribution"):
        if row[key] == "true": row[key] = True
        elif row[key] == "false": row[key] = False
    for key in ("seed", "candidate_budget", "candidate_index", "evaluations", "accepted_moves",
                "first_failure_evaluation", "NETP_contribution", "TFF_seconds", "IFF_candidate_pairs",
                "executed_candidate_pairs", "successful_case_index"):
        if row[key] not in ("", "null", None):
            try: row[key] = float(row[key]) if any(c in str(row[key]) for c in ".eE") else int(row[key])
            except Exception: pass
        elif row[key] == "null": row[key] = ""
    return row


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    tasks = []
    coverage = []
    for environment in ENVIRONMENTS:
        for profile, method_map, relations, output_name in (
            ("primary_common_noise", METHODS, RELATIONS, "output_budget1000_once_all120"),
            ("mr45_independent_transition_streams", REPEAT_METHODS, REPEAT_RELATIONS, "output_mr45_repeatability"),
        ):
            for algorithm, directory in method_map.items():
                data_root = ROOT / environment / directory / output_name / "data"
                paths = list(data_root.glob("*/*/run_*/result.json")) if data_root.exists() else []
                by_relation = defaultdict(list)
                for path in paths:
                    relation = path.parent.parent.name
                    if relation in relations:
                        by_relation[relation].append(path)
                        tasks.append((path, profile, environment, algorithm))
                for relation in relations:
                    coverage.append({
                        "profile": profile, "environment": environment, "MR": relation,
                        "algorithm": algorithm, "expected_runs": 120,
                        "result_files_found": len(by_relation[relation]),
                        "validated_complete_runs": 0, "successful_complete_runs": 0,
                        "unsuccessful_complete_runs": 0,
                        "invalid_or_unvalidated_result_files": 0,
                        "missing_runs_vs_expected": 0,
                    })

    print("Scanning", len(tasks), "result files", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        records = list(pool.map(lambda item: read_record(*item), tasks))
    lookup = {(item["profile"], item["environment"], item["MR"], item["algorithm"]): item
              for item in coverage}
    for row in records:
        key = (row["profile"], row["environment"], row["MR"], row["algorithm"])
        cover = lookup[key]
        if row["record_status"] == "complete_validated":
            cover["validated_complete_runs"] += 1
            cover["successful_complete_runs"] += int(row["found"] is True)
        else:
            cover["invalid_or_unvalidated_result_files"] += 1
    for cover in coverage:
        cover["unsuccessful_complete_runs"] = cover["validated_complete_runs"] - cover["successful_complete_runs"]
        cover["missing_runs_vs_expected"] = max(
            0, cover["expected_runs"] - cover["validated_complete_runs"]
            - cover["invalid_or_unvalidated_result_files"])

    records_path = REPORT / "rq4_run_level_records.csv"
    with records_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCHEMA, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    coverage_path = REPORT / "rq4_run_record_coverage.csv"
    with coverage_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(coverage[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(coverage)

    by_profile = defaultdict(lambda: {"rows": 0, "validated": 0, "found": 0, "unvalidated": 0})
    for row in records:
        item = by_profile[row["profile"]]
        item["rows"] += 1
        item["validated"] += row["record_status"] == "complete_validated"
        item["found"] += row["record_status"] == "complete_validated" and row["found"] is True
        item["unvalidated"] += row["record_status"] != "complete_validated"
    summary = {
        "purpose": "Run-level scalar export and completeness ledger for the RQ4 merged metrics folder.",
        "source_statistics_file": "environment_mr_metrics.csv",
        "record_files": records_path.name,
        "coverage_file": coverage_path.name,
        "record_counts_by_profile": dict(by_profile),
        "expected_primary_runs": 6 * 9 * 3 * 120,
        "expected_mr45_repeatability_runs": 6 * 2 * 3 * 120,
        "definitions": {
            "primary_common_noise": "Canonical six-environment, nine-MR budget-1000 one-run all-120-mutant experiment.",
            "mr45_independent_transition_streams": "Separate MR4/MR5 reruns; never pool with primary MR4/MR5. Missing records are listed in coverage.",
            "record_status": "complete_validated requires completion.json result size and mtime to match result.json; other result files remain included but marked unvalidated.",
            "found": "Boolean indicating whether the run generated an MR-violating test pair.",
            "TFF_IFF": "Per-run TFF and IFF values; naturally blank for unsuccessful runs.",
        },
        "source_results_modified": False,
    }
    (REPORT / "rq4_run_level_records_metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RECORDS", len(records), records_path)
    print("COVERAGE", len(coverage), coverage_path)
    print(json.dumps(summary["record_counts_by_profile"], indent=2, ensure_ascii=False))
    for row in coverage:
        if row["validated_complete_runs"] != 120 or row["invalid_or_unvalidated_result_files"]:
            print("COVERAGE_GAP", row)


if __name__ == "__main__":
    main()
