from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


RELATION_IDS = (
    "MR1.1", "MR1.2", "MR1.3", "MR2",
    "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5",
)

EXPECTED_SCORE_DEFINITIONS = {
    "MR1.1": {"euclidean_action_distance", "action_mismatch_0_or_1"},
    "MR1.2": {"euclidean_action_distance", "action_mismatch_0_or_1"},
    "MR1.3": {"euclidean_action_distance", "action_mismatch_0_or_1"},
    "MR2": {"minimum_cumulative_reward_difference_over_all_i_gt_j"},
    "MR3.1": {"minimum_normalized_tail_rmse"},
    "MR3.2": {"minimum_normalized_tail_rmse"},
    "MR3.3": {"minimum_normalized_tail_rmse"},
    "MR4": {"normalized_full_state_sequence_rmse"},
    "MR5": {"zero_padded_reward_sequence_rmse"},
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def resolve(config_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


def rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from error


def load_original(path: Path, expected_cases: int,
                  allow_forced_violations: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    manifest = read_json(path / "manifest.json")
    if manifest.get("split") != "threshold_train":
        raise ValueError(f"Original-agent data use the wrong split: {manifest.get('split')}")
    if int(manifest.get("source_case_count", -1)) != expected_cases:
        raise ValueError(f"Expected {expected_cases} original cases: {path}")
    values: dict[str, list[float]] = defaultdict(list)
    cases: dict[str, set[str]] = defaultdict(set)
    for row in rows(path / "raw_relation_values.jsonl"):
        relation = str(row["relation"])
        if relation not in EXPECTED_SCORE_DEFINITIONS:
            raise ValueError(f"Unknown relation {relation}: {path}")
        if row.get("score_definition") not in EXPECTED_SCORE_DEFINITIONS[relation]:
            raise ValueError(f"Obsolete/incompatible score definition for {relation}: {row.get('score_definition')}")
        forced = bool(row.get("forced_violation", False))
        if forced and not allow_forced_violations:
            raise ValueError(f"Original-agent {relation} has no valid relation domain: {path}")
        value = math.inf if forced else float(row["raw_score"])
        if not forced and not math.isfinite(value):
            raise ValueError(f"Non-finite score for {relation}: {path}")
        values[relation].append(value)
        cases[relation].add(str(row["case_id"]))
    for relation in RELATION_IDS:
        if len(values[relation]) != expected_cases or len(cases[relation]) != expected_cases:
            raise ValueError(f"{relation} does not contain {expected_cases} unique cases: {path}")
    return {key: np.asarray(value, dtype=np.float64) for key, value in values.items()}, manifest


def adaptive_candidates(values: np.ndarray, step: float, decrease_ratio: float,
                        maximum_epochs: int, patience: int) -> tuple[list[float], list[dict[str, Any]]]:
    """Apply the paper's increase-on-violation/decrease-otherwise rule.

    A proposed decrease is accepted only when every case observed so far remains
    satisfied. This makes each end-of-epoch candidate a zero-false-positive
    threshold while retaining the adaptive update described in Section 6.4.
    """
    if step < 0.001 or step > 0.1:
        raise ValueError(f"Step size {step} is outside the paper's [0.001, 0.1] range")
    threshold = 0.0
    seen_maximum = -np.inf
    stable_epochs = 0
    trace: list[dict[str, Any]] = []
    candidates: list[float] = []
    for epoch in range(1, maximum_epochs + 1):
        start = threshold
        increases = decreases = 0
        for score in values:
            score = float(score)
            seen_maximum = max(seen_maximum, score)
            if score >= threshold:
                increments = math.floor((score - threshold) / step) + 1
                threshold += increments * step
                increases += increments
            else:
                candidate = threshold - step * decrease_ratio
                if candidate > seen_maximum:
                    threshold = candidate
                    decreases += 1
        violations = int(np.count_nonzero(values >= threshold))
        trace.append({
            "epoch": epoch, "start_threshold": start, "end_threshold": threshold,
            "increase_steps": increases, "accepted_decreases": decreases,
            "original_violations": violations,
        })
        if violations == 0:
            candidates.append(float(threshold))
        if abs(threshold - start) <= max(np.finfo(float).eps * max(1.0, abs(threshold)), 1e-15):
            stable_epochs += 1
        else:
            stable_epochs = 0
        if stable_epochs >= patience:
            break
    if not candidates:
        raise RuntimeError("Adaptive training produced no zero-false-positive candidate")
    return sorted(set(candidates)), trace


def select_candidate(candidates: list[float], original: np.ndarray) -> float:
    ranked = [(int(np.count_nonzero(original >= threshold)), threshold)
              for threshold in candidates]
    zero_fp = [item for item in ranked if item[0] == 0]
    if not zero_fp:
        raise RuntimeError("No candidate preserves all original-agent MR satisfactions")
    _, threshold = min(zero_fp)
    return float(threshold)


def fit_thresholds(config_path: Path, output: Path | None = None) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = read_json(config_path)
    data_root = resolve(config_path, config.get("data_root", "data"))
    output = (output or resolve(config_path, config.get("results_root", "results"))).resolve()
    if output.exists():
        raise FileExistsError(f"Threshold result directory already exists: {output}")
    expected_cases = int(config.get("expected_test_cases", 4000))
    use_mutants = bool(config.get("use_mutants", False))
    expected_mutants = int(config.get("expected_mutants", 0))
    if use_mutants or expected_mutants != 0:
        raise ValueError("Threshold fitting is original-agent-only; mutant input must remain disabled")
    original, original_manifest = load_original(data_root / "original", expected_cases)
    output.mkdir(parents=True)
    trained: dict[str, Any] = {}
    all_trace: list[dict[str, Any]] = []
    for relation in RELATION_IDS:
        step = float(config["step_sizes"][relation])
        candidates, trace = adaptive_candidates(
            original[relation], step, float(config.get("decrease_ratio", 0.1)),
            int(config.get("maximum_epochs", 200)), int(config.get("convergence_patience", 3)),
        )
        threshold = select_candidate(candidates, original[relation])
        for row in trace:
            all_trace.append({"relation": relation, **row})
        trained[relation] = {
            "threshold": threshold,
            "comparison": "violation iff raw_score >= threshold",
            "step_size": step,
            "original_maximum": float(np.max(original[relation])),
            "original_false_positive_cases": int(np.count_nonzero(original[relation] >= threshold)),
            "validated_mutants": 0,
            "killed_mutants": None,
            "mutant_detection_rate": None,
            "candidate_count": len(candidates),
            "epochs": len(trace),
            "converged": len(trace) < int(config.get("maximum_epochs", 200)),
        }
    result = {
        "protocol": "MT4DRL_Extension Section 6.4 Step 1",
        "environment": config["environment"],
        "relations": trained,
        "thresholds": {relation: trained[relation]["threshold"] for relation in RELATION_IDS},
        "training_test_cases": expected_cases,
        "validation_mutants": 0,
        "mutant_split": None,
        "mutants_used_for_threshold_training": False,
        "evaluation_mutants_used": False,
        "original_policy": original_manifest.get("policy"),
        "source_cases_sha256": original_manifest["source_cases_sha256"],
        "mutants": [],
        "selection_rule": "zero original-agent violations; select the smallest converged adaptive candidate",
        "strict_relation": "raw_score < threshold",
    }
    atomic_json(output / "thresholds.json", result)
    atomic_json(output / "thresholds_flat.json", result["thresholds"])
    with (output / "training_trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_trace[0]))
        writer.writeheader(); writer.writerows(all_trace)
    lines = [f"# Threshold training: {config['environment']}", "",
             "All thresholds use `raw_score < threshold`; equality is a violation.", "",
             "Thresholds were calibrated only on 4,000 original-agent test cases; no mutant data were used.", "",
             "| MR | Threshold | Original FPs |",
             "|---|---:|---:|"]
    for relation in RELATION_IDS:
        item = trained[relation]
        lines.append(f"| {relation} | {item['threshold']:.12g} | {item['original_false_positive_cases']} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Section 6.4 Step-1 MR thresholds from collected raw scores")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = fit_thresholds(arguments.config, arguments.output)
    print(json.dumps({"environment": result["environment"], "thresholds": result["thresholds"]}, indent=2))


if __name__ == "__main__":
    main()
