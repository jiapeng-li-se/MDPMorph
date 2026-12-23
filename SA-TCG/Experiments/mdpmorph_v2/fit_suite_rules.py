from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mdpmorph_mrs.core import RELATION_IDS


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def smallest_k(counts: np.ndarray, suite_size: int, target_fpr: float) -> tuple[int, int]:
    allowed = math.floor(target_fpr * len(counts) + 1e-12)
    for k in range(1, suite_size + 1):
        false_suites = int(np.count_nonzero(counts >= k))
        if false_suites <= allowed:
            return k, false_suites
    return suite_size + 1, 0


def fit(config_path: Path) -> dict[str, Any]:
    config = read_json(config_path)
    root = config_path.parent
    raw_root = (root / config["raw_original"]).resolve()
    raw_file = raw_root / "raw_relation_values.jsonl"
    manifest = read_json(raw_root / "manifest.json")
    if manifest.get("split") != "threshold_train":
        raise ValueError("Suite rules must be fitted only from threshold_train cases")
    values: dict[str, list[tuple[int, float]]] = defaultdict(list)
    with raw_file.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("forced_violation"):
                raise ValueError(f"Forced violations are not allowed in original calibration: {row.get('case_id')}/{row.get('relation')}")
            if not row.get("applicable", True):
                continue
            if row.get("raw_score") is None:
                raise ValueError(f"Missing score in an applicable calibration row: {row.get('case_id')}/{row.get('relation')}")
            values[row["relation"]].append((int(row["suite_id"]), float(row["raw_score"])))
    suite_ids = sorted({suite for rows in values.values() for suite, _ in rows})
    calibration_count = int(config.get("calibration_suite_count", 32))
    if calibration_count <= 0 or calibration_count >= len(suite_ids):
        raise ValueError("calibration_suite_count must leave at least one internal validation suite")
    calibration_suites = set(suite_ids[:calibration_count])
    validation_suites = set(suite_ids[calibration_count:])
    suite_size = int(config.get("cases_per_suite", 100))
    target_fpr = float(config.get("target_suite_false_positive_rate", 0.05))
    quantile = float(config.get("pair_threshold_quantile", 0.95))
    binary_mr1 = bool(config.get("binary_mr1", False))
    tolerances = config.get("identity_tolerances", {"MR4": 1e-8, "MR5": 1e-6})
    fit_relations = set(config.get("fit_relations", RELATION_IDS))
    unknown = fit_relations - set(RELATION_IDS)
    if unknown:
        raise ValueError(f"Unknown fit_relations: {sorted(unknown)}")
    base_payload = None
    if config.get("base_rules"):
        base_payload = read_json((root / config["base_rules"]).resolve())
    rules: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    for relation in RELATION_IDS:
        if relation not in fit_relations:
            if base_payload is None:
                raise ValueError(f"No base rule supplied for relation excluded from fitting: {relation}")
            rules[relation] = dict(base_payload["rules"][relation])
            if config.get("deactivate_base_rules", False):
                rules[relation]["active"] = False
                rules[relation]["inactive_reason"] = "not_part_of_repeatability_profile"
            trace.append({
                "relation": relation, "suite_id": "", "role": "reused_base_rule",
                "pair_threshold": rules[relation]["pair_threshold"], "exceedance_count": "",
                "required_violations": rules[relation]["required_violations"], "killed": "",
                "active": rules[relation].get("active", True), "reason": str(config["base_rules"]),
            })
            continue
        rows = values[relation]
        calibration_values = np.asarray([v for s, v in rows if s in calibration_suites], dtype=np.float64)
        if calibration_values.size == 0:
            rules[relation] = {
                "pair_threshold": 0.0,
                "required_violations": suite_size + 1,
                "active": False,
                "inactive_reason": "no_applicable_original_pairs_in_assumption_compliant_domain",
                "threshold_source": "not fitted",
                "calibration_false_positive_suites": 0,
                "calibration_suite_count": len(calibration_suites),
                "calibration_suite_fpr": 0.0,
                "validation_false_positive_suites": 0,
                "validation_suite_count": len(validation_suites),
                "validation_suite_fpr": 0.0,
                "calibration_count_min": 0,
                "calibration_count_median": 0.0,
                "calibration_count_max": 0,
                "applicable_calibration_pairs": 0,
                "applicable_validation_pairs": 0,
            }
            trace.append({
                "relation": relation, "suite_id": "", "role": "inactive",
                "pair_threshold": 0.0, "exceedance_count": 0,
                "required_violations": suite_size + 1, "killed": 0,
                "active": False,
                "reason": "no applicable original pairs",
            })
            continue
        if binary_mr1 and relation.startswith("MR1"):
            pair_threshold = 0.5
            threshold_source = "fixed between the discrete scores 0 and 1"
        elif relation in tolerances and np.max(np.abs(calibration_values)) <= float(tolerances[relation]):
            pair_threshold = float(tolerances[relation])
            threshold_source = "pre-registered numerical tolerance for an identity relation"
        else:
            try:
                pair_threshold = float(np.quantile(calibration_values, quantile, method="higher"))
            except TypeError:  # NumPy < 1.22
                pair_threshold = float(np.quantile(calibration_values, quantile, interpolation="higher"))
            threshold_source = f"original-agent calibration quantile q={quantile}"
        # MR4/MR5 distances are nonnegative. If the empirical quantile falls
        # on a pile of exact zeros, the >= violation rule would mark every
        # zero-distance original pair as a violation and deactivate the MR.
        # Apply the pre-registered numerical identity tolerance as a floor;
        # this uses only original-agent calibration data, never mutant scores.
        if relation in tolerances and pair_threshold < float(tolerances[relation]):
            pair_threshold = float(tolerances[relation])
            threshold_source += "; pre-registered identity-tolerance floor"
        counts: dict[int, int] = {suite: 0 for suite in suite_ids}
        for suite, score in rows:
            counts[suite] += int(score >= pair_threshold)
        calibration_counts = np.asarray([counts[s] for s in sorted(calibration_suites)], dtype=np.int32)
        validation_counts = np.asarray([counts[s] for s in sorted(validation_suites)], dtype=np.int32)
        k, calibration_false = smallest_k(calibration_counts, suite_size, target_fpr)
        active = k <= suite_size
        validation_false = int(np.count_nonzero(validation_counts >= k)) if active else 0
        rules[relation] = {
            "pair_threshold": pair_threshold,
            "required_violations": int(k),
            "active": active,
            "threshold_source": threshold_source,
            "calibration_false_positive_suites": calibration_false,
            "calibration_suite_count": len(calibration_counts),
            "calibration_suite_fpr": calibration_false / len(calibration_counts),
            "validation_false_positive_suites": validation_false,
            "validation_suite_count": len(validation_counts),
            "validation_suite_fpr": validation_false / len(validation_counts),
            "calibration_count_min": int(np.min(calibration_counts)),
            "calibration_count_median": float(np.median(calibration_counts)),
            "calibration_count_max": int(np.max(calibration_counts)),
            "applicable_calibration_pairs": int(sum(s in calibration_suites for s, _ in rows)),
            "applicable_validation_pairs": int(sum(s in validation_suites for s, _ in rows)),
        }
        for suite in suite_ids:
            trace.append({
                "relation": relation, "suite_id": suite,
                "role": "calibration" if suite in calibration_suites else "internal_validation",
                "pair_threshold": pair_threshold, "exceedance_count": counts[suite],
                "required_violations": k, "killed": int(active and counts[suite] >= k),
                "active": active, "reason": "",
            })
    payload = {
        "protocol": "MDPMorph v2 original-only suite calibration",
        "environment": config["environment"],
        "uses_mutants": False,
        "fit_relations": sorted(fit_relations),
        "base_rules": config.get("base_rules"),
        "deactivate_base_rules": bool(config.get("deactivate_base_rules", False)),
        "selection_rule": "pair threshold from original scores; smallest k controlling calibration suite FPR",
        "pair_threshold_quantile": quantile,
        "target_suite_false_positive_rate": target_fpr,
        "calibration_suites": sorted(calibration_suites),
        "internal_validation_suites": sorted(validation_suites),
        "cases_per_suite": suite_size,
        "source_cases_sha256": manifest["source_cases_sha256"],
        "rules": rules,
    }
    output = (root / config.get("rules_output", "rules")).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing rules: {output}")
    output.mkdir(parents=True)
    atomic_json(output / "suite_rules.json", payload)
    with (output / "calibration_trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "relation", "suite_id", "role", "pair_threshold", "exceedance_count",
            "required_violations", "killed", "active", "reason",
        ])
        writer.writeheader(); writer.writerows(trace)
    lines = [
        f"# Suite-calibrated MR rules: {config['environment']}", "",
        "No mutant output was used to choose a pair threshold or k.", "",
        "| MR | Pair threshold | Required violations | Calibration FPR | Validation FPR | Active |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for relation in RELATION_IDS:
        item = rules[relation]
        lines.append(
            f"| {relation} | {item['pair_threshold']:.12g} | {item['required_violations']} | "
            f"{item['calibration_suite_fpr']:.4f} | {item['validation_suite_fpr']:.4f} | {item['active']} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit original-only suite-level k-of-n MR rules")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    fit(args.config.resolve())


if __name__ == "__main__":
    main()
