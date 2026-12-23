"""Summarize validated MR4/MR5 repeatability reruns in a new report folder."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from mdpmorph_mrs.runner import read_json
from mdpmorph_mrs.core import RELATION_IDS

from .audit_mr45_repeatability import (
    ENVIRONMENTS,
    METHOD_DIRECTORIES,
    RELATIONS,
    ROOT,
    audit_config,
)
from .batch_pipeline import resolve
from .summarize_environment_mr_netp_tff_iff import read_completed_result


def summarize() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    audits = []
    rows: list[dict[str, Any]] = []
    for environment in ENVIRONMENTS:
        for directory in METHOD_DIRECTORIES:
            config_path = ROOT / environment / directory / "config.json"
            audit = audit_config(config_path)
            audits.append(audit)
            if (audit["active_output_lock"] or audit["complete"] != 240
                    or audit["missing"] or audit["invalid_or_incomplete"]):
                raise RuntimeError(
                    f"Cannot create final report: {environment}/{audit['method']} "
                    f"has {audit['complete']}/240 valid runs, "
                    f"{audit['missing']} missing, "
                    f"{audit['invalid_or_incomplete']} invalid, "
                    f"lock={audit['active_output_lock']}.")
            config = read_json(config_path)
            output = resolve(config_path.parent, config["output_root"])
            from .batch_pipeline import build_search_inventory, select_mutants
            mutants = select_mutants(
                config, build_search_inventory(config, config_path))
            for relation in RELATIONS:
                records = []
                rel_index = RELATION_IDS.index(relation)
                for mutant_index, mutant in enumerate(mutants):
                    seed = (int(config.get("seed_base", 930000))
                            + rel_index * 10000 + mutant_index * 100)
                    result = output / "data" / mutant["mutant_id"] / relation / f"run_01_seed{seed}" / "result.json"
                    record = read_completed_result(result)
                    if record is None:
                        raise RuntimeError(f"Completion marker/result mismatch: {result}")
                    records.append(record)
                successes = [item for item in records if item["found"]]
                rows.append({
                    "environment": environment,
                    "MR": relation,
                    "algorithm": audit["method"],
                    "completed_runs": len(records),
                    "NETP_total": sum(item["netp"] for item in records),
                    "NETP_success_rate": mean(item["netp"] for item in records),
                    "successful_runs_for_TFF_IFF": len(successes),
                    "TFF_mean_seconds_success_only": (
                        mean(item["tff"] for item in successes) if successes else None),
                    "IFF_mean_candidates_success_only": (
                        mean(item["iff"] for item in successes) if successes else None),
                    "CPU_seconds_mean_all": mean(item["cpu"] for item in records),
                    "CPU_seconds_per_effective_pair": (
                        sum(item["cpu"] for item in records) / len(successes)
                        if successes else None),
                })
    fpr_warnings = [
        f"{row['environment']} {relation}: original-only validation suite FPR "
        f"{float(info['validation_suite_fpr']):.3f} exceeds 0.05"
        for row in audits
        for relation, info in row["thresholds"].items()
        if info["validation_suite_fpr"] is not None
        and float(info["validation_suite_fpr"]) > 0.05
    ]
    metadata = {
        "protocol": "mr45_repeatability_budget1000_once_all120",
        "environments": list(ENVIRONMENTS),
        "methods": [row["method"] for row in audits[:3]],
        "relations": list(RELATIONS),
        "runs_per_environment_method_relation": 120,
        "total_expected_result_files": 6 * 3 * 2 * 120,
        "repeatability": "three independently seeded transition-noise streams; MR5 compares cumulative reward prefixes",
        "threshold_provenance": "original-agent calibration only; no mutant data used for threshold fitting",
        "interpretation_warnings": fpr_warnings + [
            "CartPole MR5 uses the existing internal original-agent validation split; it has no external validation in this rerun.",
            "HalfCheetah MR5 previously showed 1/10 false-positive suites in external original-agent validation; report this limitation.",
        ],
        "TFF_IFF": "means over successful runs only; unsuccessful runs excluded",
        "CPU_seconds_mean_all": "mean process_cpu_seconds over all 120 completed runs, successful and unsuccessful",
        "CPU_seconds_per_effective_pair": "total process_cpu_seconds divided by successful runs; no value when there are no successes",
        "audit_rows": audits,
        "source_results_modified": False,
    }
    return rows, metadata


def main() -> None:
    rows, metadata = summarize()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / f"search_six_env_mr45_repeatability_metrics_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    csv_path = output / "environment_mr45_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"REPORT {output}")
    for row in rows:
        print(f"{row['environment']} {row['MR']} {row['algorithm']}: "
              f"NETP={row['NETP_total']}/120, "
              f"TFF={row['TFF_mean_seconds_success_only']}, "
              f"IFF={row['IFF_mean_candidates_success_only']}")


if __name__ == "__main__":
    main()
