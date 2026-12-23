from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Iterable

import numpy as np


RELATIONS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5")
RELATION_ARGUMENT = ",".join(RELATIONS)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def resolve(config_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def operator_level(item: dict[str, Any]) -> str | None:
    spec = item.get("spec") or {}
    for key in ("mutation_level", "level", "severity"):
        if key in item:
            return str(item[key])
        if key in spec:
            return str(spec[key])
    mutant_id = str(item.get("id", ""))
    if "_L1_" in mutant_id:
        return "L1"
    if "_L2_" in mutant_id:
        return "L2"
    if item.get("changed_value") is not None:
        return str(item["changed_value"])
    return None


def build_inventory(config_path: Path) -> list[dict[str, Any]]:
    config = read_json(config_path)
    model_manifest_path = resolve(config_path, config["model_level_manifest"])
    training_manifest_path = resolve(config_path, config["training_fault_manifest"])
    model_manifest = read_json(model_manifest_path)
    training_manifest = read_json(training_manifest_path)

    inventory: list[dict[str, Any]] = []
    for item in model_manifest.get("mutants", []):
        if item.get("split") != "evaluation":
            continue
        model = (model_manifest_path.parent / item["path"]).resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
        actual_hash = file_sha256(model)
        recorded_hash = item.get("sha256")
        if recorded_hash and actual_hash != recorded_hash:
            raise ValueError(f"Model hash mismatch: {model}")
        inventory.append({
            "mutant_id": str(item["id"]),
            "family": "DeepMutation",
            "operator": str(item.get("operator", "unknown")),
            "mutation_level": operator_level(item),
            "policy_kind": "model_mutant",
            "model": str(model),
            "sha256": actual_hash,
            "source_id": item.get("source_id"),
        })

    accepted_roles = set(config.get("training_fault_roles", ["fault_evaluation", "evaluation_only"]))
    for item in training_manifest.get("jobs", []):
        if item.get("role") not in accepted_roles:
            continue
        relative_output = item.get("output") or f"runs/{item['id']}"
        model = (training_manifest_path.parent / relative_output / "best_model.zip").resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
        inventory.append({
            "mutant_id": str(item["id"]),
            "family": "muPRL",
            "operator": str(item.get("operator", "unknown")),
            "mutation_level": operator_level(item),
            "policy_kind": "sb3",
            "model": str(model),
            "sha256": file_sha256(model),
            "source_id": item.get("paired_control"),
        })

    expected_model = int(config.get("expected_model_level_mutants", 80))
    expected_training = int(config.get("expected_training_fault_mutants", 40))
    model_count = sum(item["family"] == "DeepMutation" for item in inventory)
    training_count = sum(item["family"] == "muPRL" for item in inventory)
    if model_count != expected_model or training_count != expected_training:
        raise ValueError(
            f"Expected {expected_model} DeepMutation and {expected_training} muPRL mutants; "
            f"found {model_count} and {training_count}"
        )
    identifiers = [item["mutant_id"] for item in inventory]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate evaluation mutant IDs")
    expected_total = int(config.get("expected_total_mutants", expected_model + expected_training))
    if len(inventory) != expected_total:
        raise ValueError(f"Expected {expected_total} evaluation mutants; found {len(inventory)}")
    requested_priority = config.get("mutant_family_priority", ["DeepMutation", "muPRL"])
    if not isinstance(requested_priority, list) or set(requested_priority) != {"DeepMutation", "muPRL"}:
        raise ValueError(
            "mutant_family_priority must list DeepMutation and muPRL exactly once"
        )
    family_rank = {family: rank for rank, family in enumerate(requested_priority)}
    return sorted(
        inventory,
        key=lambda item: (family_rank[item["family"]], item["operator"], item["mutant_id"]),
    )


def write_inventory(config_path: Path, inventory: list[dict[str, Any]]) -> None:
    config = read_json(config_path)
    root = resolve(config_path, config.get("output_root", "output"))
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "environment": config["environment"],
        "split": "evaluation",
        "total_mutants": len(inventory),
        "family_counts": {
            family: sum(item["family"] == family for item in inventory)
            for family in ("DeepMutation", "muPRL")
        },
        "mutants": inventory,
    }
    atomic_json(root / "evaluation_inventory.json", payload)
    with (root / "evaluation_inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["mutant_id", "family", "operator", "mutation_level", "policy_kind", "model", "sha256", "source_id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(inventory)


def is_complete(output: Path, expected_cases: int, expected_hash: str,
                expected_suites: int = 10) -> bool:
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = read_json(manifest_path)
    common = (
        manifest.get("split") == "evaluation"
        and int(manifest.get("source_case_count", -1)) == expected_cases
        and manifest.get("policy", {}).get("sha256") == expected_hash
    )
    if not common:
        return False
    if manifest.get("evaluation_mode") == "exact_ms_fast":
        return (
            (output / "fast_kill_decisions.json").is_file()
            and int(manifest.get("decision_count", -1)) == expected_suites * len(RELATIONS)
        )
    return (
        (output / "raw_relation_values.jsonl").is_file()
        and int(manifest.get("result_row_count", -1)) == expected_cases * len(RELATIONS)
    )


def preserve_incomplete(output: Path) -> None:
    if output.exists():
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = output.with_name(output.name + f".incomplete_{stamp}")
        shutil.move(str(output), str(destination))
        print(f"PRESERVED incomplete output as {destination}", flush=True)


def execute_job(runner: Path, mr_config: Path, thresholds: Path, model: Path,
                policy_kind: str, output: Path, log: Path, expected_cases: int,
                expected_hash: str, expected_suites: int, evaluation_mode: str) -> None:
    if is_complete(output, expected_cases, expected_hash, expected_suites):
        print(f"SKIP complete {output.name}", flush=True)
        return
    preserve_incomplete(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    if evaluation_mode == "exact_ms_fast":
        command = [
            sys.executable, "-u", "-m", "mdpmorph_mrs.fast_runner",
            "--config", str(mr_config), "--thresholds", str(thresholds),
            "--model", str(model), "--policy-kind", policy_kind,
            "--split", "evaluation", "--output", str(output),
        ]
    elif evaluation_mode == "full":
        command = [
            sys.executable, "-u", str(runner), "--config", str(mr_config),
            "--model", str(model), "--policy-kind", policy_kind,
            "--relations", RELATION_ARGUMENT, "--split", "evaluation", "--output", str(output),
        ]
    else:
        raise ValueError(f"Unknown evaluation_mode: {evaluation_mode}")
    print(f"COLLECT {output.name}", flush=True)
    environment = os.environ.copy()
    environment.setdefault("PYTHONHASHSEED", "0")
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=environment,
        )
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            match = re.search(r"completed\s+(\d+)/(\d+)\s+source cases", line)
            if match and (int(match.group(1)) % 100 == 0 or match.group(1) == match.group(2)):
                print(f"[{output.name}] {line.strip()}", flush=True)
            elif evaluation_mode == "exact_ms_fast" and " MRs killed" in line:
                print(f"[{output.name}] {line.strip()}", flush=True)
        code = process.wait()
    if code:
        detail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"MR evaluation failed for {model}; see {log}\nLast log lines:\n{detail}")
    if not is_complete(output, expected_cases, expected_hash, expected_suites):
        raise RuntimeError(f"Collector produced incomplete output: {output}")


def collect_original(config_path: Path) -> None:
    config = read_json(config_path)
    runner = resolve(config_path, config["mr_runner"])
    mr_config = resolve(config_path, config["mr_config"])
    thresholds = resolve(config_path, config["thresholds"])
    model = resolve(config_path, config["original_model"])
    output_root = resolve(config_path, config.get("output_root", "output"))
    logs_root = resolve(config_path, config.get("logs_root", "logs"))
    for path in (runner, mr_config, thresholds, model):
        if not path.is_file():
            raise FileNotFoundError(path)
    execute_job(
        runner, mr_config, thresholds, model, config.get("original_policy_kind", "sb3"),
        output_root / "data" / "original", logs_root / "original.log",
        int(config.get("expected_evaluation_cases", 1000)), file_sha256(model),
        int(config.get("expected_evaluation_suites", 10)),
        config.get("evaluation_mode", "full"),
    )


def collect_mutants(config_path: Path, workers: int, limit_mutants: int | None) -> None:
    config = read_json(config_path)
    inventory = build_inventory(config_path)
    write_inventory(config_path, inventory)
    selected = inventory[:limit_mutants] if limit_mutants else inventory
    runner = resolve(config_path, config["mr_runner"])
    mr_config = resolve(config_path, config["mr_config"])
    thresholds = resolve(config_path, config["thresholds"])
    output_root = resolve(config_path, config.get("output_root", "output"))
    logs_root = resolve(config_path, config.get("logs_root", "logs"))
    expected_cases = int(config.get("expected_evaluation_cases", 1000))
    expected_suites = int(config.get("expected_evaluation_suites", 10))
    evaluation_mode = config.get("evaluation_mode", "full")

    def run(item: dict[str, Any]) -> None:
        execute_job(
            runner, mr_config, thresholds, Path(item["model"]), item["policy_kind"],
            output_root / "data" / "mutants" / item["mutant_id"],
            logs_root / "mutants" / f"{item['mutant_id']}.log",
            expected_cases, item["sha256"], expected_suites, evaluation_mode,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, item) for item in selected]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def jsonl_rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error


def analyse_output(output: Path, thresholds: dict[str, float], expected_cases: int,
                   expected_suites: int, cases_per_suite: int,
                   expected_source_hash: str | None) -> tuple[dict[tuple[int, str], dict[str, Any]], str]:
    manifest = read_json(output / "manifest.json")
    source_hash = str(manifest["source_cases_sha256"])
    if expected_source_hash is not None and source_hash != expected_source_hash:
        raise ValueError(f"Evaluation test archive mismatch: {output}")
    if int(manifest.get("source_case_count", -1)) != expected_cases:
        raise ValueError(f"Expected {expected_cases} evaluation cases: {output}")
    if manifest.get("evaluation_mode") == "exact_ms_fast":
        payload = read_json(output / "fast_kill_decisions.json")
        grouped: dict[tuple[int, str], dict[str, Any]] = {}
        for decision in payload.get("decisions", []):
            suite_id = int(decision["suite_id"])
            relation = str(decision["relation"])
            key = (suite_id, relation)
            if key in grouped:
                raise ValueError(f"Duplicate fast decision {suite_id}/{relation}: {output}")
            killed = bool(decision["killed"])
            grouped[key] = {
                "violations": int(killed),
                "evaluated_pairs": int(decision["evaluated_pairs"]),
                "test_pairs": int(decision["suite_size"]),
                "complete_failure_rate": int(decision["evaluated_pairs"]) == int(decision["suite_size"]),
                "killed": killed,
            }
        suite_ids = sorted({key[0] for key in grouped})
        if len(suite_ids) != expected_suites:
            raise ValueError(f"Expected {expected_suites} evaluation suites; found {len(suite_ids)} in {output}")
        for suite_id in suite_ids:
            for relation in RELATIONS:
                value = grouped.get((suite_id, relation))
                if value is None or value["test_pairs"] != cases_per_suite:
                    raise ValueError(f"Incomplete fast decision {suite_id}/{relation}: {output}")
                if not 1 <= value["evaluated_pairs"] <= cases_per_suite:
                    raise ValueError(f"Invalid evaluated-pair count {suite_id}/{relation}: {output}")
        return grouped, source_hash

    grouped: dict[tuple[int, str], dict[str, Any]] = {}
    for row in jsonl_rows(output / "raw_relation_values.jsonl"):
        relation = str(row["relation"])
        if relation not in thresholds:
            raise ValueError(f"Unknown relation {relation}: {output}")
        suite_id = int(row["suite_id"])
        key = (suite_id, relation)
        value = grouped.setdefault(key, {"cases": set(), "violations": 0})
        case_id = str(row["case_id"])
        if case_id in value["cases"]:
            raise ValueError(f"Duplicate {case_id}/{relation}: {output}")
        value["cases"].add(case_id)
        forced = bool(row.get("forced_violation", False))
        violation = forced or float(row["raw_score"]) >= thresholds[relation]
        value["violations"] += int(violation)
    suite_ids = sorted({key[0] for key in grouped})
    if len(suite_ids) != expected_suites:
        raise ValueError(f"Expected {expected_suites} evaluation suites; found {len(suite_ids)} in {output}")
    for suite_id in suite_ids:
        for relation in RELATIONS:
            value = grouped.get((suite_id, relation))
            if value is None or len(value["cases"]) != cases_per_suite:
                raise ValueError(f"Incomplete suite {suite_id}/{relation}: {output}")
            value.update({
                "evaluated_pairs": cases_per_suite,
                "test_pairs": cases_per_suite,
                "complete_failure_rate": True,
                "killed": value["violations"] > 0,
            })
    return grouped, source_hash


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(config_path: Path) -> dict[str, Any]:
    config = read_json(config_path)
    inventory = build_inventory(config_path)
    output_root = resolve(config_path, config.get("output_root", "output"))
    result_root = resolve(config_path, config.get("results_root", "results"))
    threshold_payload = read_json(resolve(config_path, config["thresholds"]))
    thresholds = {relation: float(threshold_payload["thresholds"][relation]) for relation in RELATIONS}
    expected_cases = int(config.get("expected_evaluation_cases", 1000))
    expected_suites = int(config.get("expected_evaluation_suites", 10))
    cases_per_suite = int(config.get("cases_per_suite", 100))
    if expected_cases != expected_suites * cases_per_suite:
        raise ValueError("Evaluation case count must equal suites times cases per suite")

    original, source_hash = analyse_output(
        output_root / "data" / "original", thresholds, expected_cases,
        expected_suites, cases_per_suite, None,
    )
    original_rows: list[dict[str, Any]] = []
    for (suite_id, relation), value in sorted(original.items()):
        original_rows.append({
            "suite_id": suite_id, "relation": relation,
            "violating_pairs": value["violations"],
            "evaluated_pairs": value["evaluated_pairs"],
            "test_pairs": value["test_pairs"],
            "false_positive_rate": (
                value["violations"] / value["test_pairs"]
                if value["complete_failure_rate"] else None
            ),
            "complete_failure_rate": int(value["complete_failure_rate"]),
        })

    detailed: list[dict[str, Any]] = []
    kill_matrix: dict[str, dict[str, bool]] = {}
    metadata = {item["mutant_id"]: item for item in inventory}
    for ordinal, item in enumerate(inventory, 1):
        output = output_root / "data" / "mutants" / item["mutant_id"]
        if not is_complete(output, expected_cases, item["sha256"], expected_suites):
            raise RuntimeError(f"Missing or incomplete mutant evaluation: {item['mutant_id']}")
        grouped, _ = analyse_output(
            output, thresholds, expected_cases, expected_suites, cases_per_suite, source_hash,
        )
        matrix = {relation: False for relation in RELATIONS}
        for (suite_id, relation), value in sorted(grouped.items()):
            killed = value["killed"]
            matrix[relation] = matrix[relation] or killed
            detailed.append({
                "mutant_id": item["mutant_id"], "family": item["family"],
                "operator": item["operator"], "mutation_level": item["mutation_level"],
                "suite_id": suite_id, "relation": relation,
                "violating_pairs": value["violations"],
                "evaluated_pairs": value["evaluated_pairs"],
                "test_pairs": value["test_pairs"],
                "failure_detection_rate": (
                    value["violations"] / value["test_pairs"]
                    if value["complete_failure_rate"] else None
                ),
                "complete_failure_rate": int(value["complete_failure_rate"]),
                "killed": int(killed),
            })
        kill_matrix[item["mutant_id"]] = matrix
        print(f"SUMMARIZE {ordinal}/{len(inventory)} {item['mutant_id']}", flush=True)

    families = {
        "All": [item["mutant_id"] for item in inventory],
        "DeepMutation": [item["mutant_id"] for item in inventory if item["family"] == "DeepMutation"],
        "muPRL": [item["mutant_id"] for item in inventory if item["family"] == "muPRL"],
    }
    by_key = {(row["mutant_id"], row["suite_id"], row["relation"]): bool(row["killed"]) for row in detailed}
    suite_ids = sorted({row["suite_id"] for row in detailed})
    scores: list[dict[str, Any]] = []
    for family, mutant_ids in families.items():
        for suite_id in suite_ids:
            for relation in (*RELATIONS, "ALL_MRS"):
                killed = 0
                for mutant_id in mutant_ids:
                    detected = (
                        any(by_key[(mutant_id, suite_id, candidate)] for candidate in RELATIONS)
                        if relation == "ALL_MRS" else by_key[(mutant_id, suite_id, relation)]
                    )
                    killed += int(detected)
                scores.append({
                    "family": family, "suite_id": suite_id, "relation": relation,
                    "killed_mutants": killed, "total_mutants": len(mutant_ids),
                    "mutation_score": killed / len(mutant_ids),
                })

    summary_rows: list[dict[str, Any]] = []
    for family in families:
        for relation in (*RELATIONS, "ALL_MRS"):
            values = np.asarray([
                row["mutation_score"] for row in scores
                if row["family"] == family and row["relation"] == relation
            ], dtype=np.float64)
            summary_rows.append({
                "family": family, "relation": relation,
                "minimum": float(np.min(values)), "maximum": float(np.max(values)),
                "median": float(np.median(values)), "average": float(np.mean(values)),
                "standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "suite_count": len(values), "mutant_count": len(families[family]),
            })

    full_pool_rows: list[dict[str, Any]] = []
    for family, mutant_ids in families.items():
        for relation in (*RELATIONS, "ALL_MRS"):
            killed = 0
            for mutant_id in mutant_ids:
                detected = (
                    any(kill_matrix[mutant_id][candidate] for candidate in RELATIONS)
                    if relation == "ALL_MRS" else kill_matrix[mutant_id][relation]
                )
                killed += int(detected)
            full_pool_rows.append({
                "family": family, "relation": relation, "killed_mutants": killed,
                "total_mutants": len(mutant_ids), "mutation_score": killed / len(mutant_ids),
            })

    kill_rows: list[dict[str, Any]] = []
    for mutant_id, matrix in sorted(kill_matrix.items()):
        item = metadata[mutant_id]
        kill_rows.append({
            "mutant_id": mutant_id, "family": item["family"], "operator": item["operator"],
            "mutation_level": item["mutation_level"],
            **{relation: int(matrix[relation]) for relation in RELATIONS},
            "killed_by_any_mr": int(any(matrix.values())),
            "number_of_killing_mrs": sum(matrix.values()),
        })

    original_violations = sum(row["violating_pairs"] for row in original_rows)
    environment_average = {
        family: float(np.mean([
            row["average"] for row in summary_rows
            if row["family"] == family and row["relation"] in RELATIONS
        ])) for family in families
    }
    result = {
        "protocol": "MT4DRL_Extension Sections 6.4 Step 2 and 6.5",
        "environment": config["environment"],
        "evaluation_suites": expected_suites,
        "cases_per_suite": cases_per_suite,
        "evaluation_test_cases": expected_cases,
        "mutants": {family: len(ids) for family, ids in families.items()},
        "thresholds": thresholds,
        "threshold_source": str(resolve(config_path, config["thresholds"])),
        "source_cases_sha256": source_hash,
        "original_violating_pairs": original_violations,
        "original_zero_false_positives": original_violations == 0,
        "environment_average_mutation_score": environment_average,
        "definition": "For each MR and suite, MS = mutants killed by at least one violating pair / total mutants.",
        "comparison": "violation iff forced_violation=true or raw_score >= threshold",
        "evaluation_mode": config.get("evaluation_mode", "full"),
        "exact_ms_fast_note": (
            "Early stopping preserves every per-suite/per-MR killed decision and all mutation scores. "
            "Failure-detection rates are reported only for outputs that evaluated all pairs."
        ),
        "summary": summary_rows,
        "full_evaluation_pool": full_pool_rows,
    }
    result_root.mkdir(parents=True, exist_ok=True)
    atomic_json(result_root / "mutation_scores.json", result)
    write_csv(result_root / "original_false_positives.csv", original_rows,
              ["suite_id", "relation", "violating_pairs", "evaluated_pairs", "test_pairs",
               "false_positive_rate", "complete_failure_rate"])
    write_csv(result_root / "mutant_relation_suite.csv", detailed,
              ["mutant_id", "family", "operator", "mutation_level", "suite_id", "relation",
               "violating_pairs", "evaluated_pairs", "test_pairs", "failure_detection_rate",
               "complete_failure_rate", "killed"])
    write_csv(result_root / "mutation_scores_by_suite.csv", scores,
              ["family", "suite_id", "relation", "killed_mutants", "total_mutants", "mutation_score"])
    write_csv(result_root / "mutation_score_summary.csv", summary_rows,
              ["family", "relation", "minimum", "maximum", "median", "average",
               "standard_deviation", "suite_count", "mutant_count"])
    write_csv(result_root / "full_pool_mutation_scores.csv", full_pool_rows,
              ["family", "relation", "killed_mutants", "total_mutants", "mutation_score"])
    write_csv(result_root / "mutant_kill_matrix.csv", kill_rows,
              ["mutant_id", "family", "operator", "mutation_level", *RELATIONS,
               "killed_by_any_mr", "number_of_killing_mrs"])

    lines = [
        f"# MR mutation-score evaluation: {config['environment']}", "",
        f"- Evaluation mutants: {len(inventory)} (80 DeepMutation + 40 muPRL)",
        f"- Test suites: {expected_suites} x {cases_per_suite} cases",
        f"- Original-agent violating pairs: {original_violations}",
        f"- Average MS across the nine MRs: {environment_average['All']:.4f}", "",
        "| MR | Min MS | Max MS | Median MS | Average MS |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        if row["family"] == "All":
            lines.append(
                f"| {row['relation']} | {row['minimum']:.4f} | {row['maximum']:.4f} | "
                f"{row['median']:.4f} | {row['average']:.4f} |"
            )
    (result_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def validate_only(config_path: Path) -> None:
    config = read_json(config_path)
    evaluation_mode = config.get("evaluation_mode", "full")
    if evaluation_mode not in {"full", "exact_ms_fast"}:
        raise ValueError(f"Unknown evaluation_mode: {evaluation_mode}")
    if evaluation_mode == "exact_ms_fast":
        fast_runner = Path(__file__).resolve().parents[1] / "mdpmorph_mrs" / "fast_runner.py"
        if not fast_runner.is_file():
            raise FileNotFoundError(fast_runner)
    inventory = build_inventory(config_path)
    thresholds = read_json(resolve(config_path, config["thresholds"]))
    missing = set(RELATIONS) - set(thresholds.get("thresholds", {}))
    if missing:
        raise ValueError(f"Missing trained thresholds: {sorted(missing)}")
    for key in ("mr_runner", "mr_config", "original_model"):
        if not resolve(config_path, config[key]).is_file():
            raise FileNotFoundError(resolve(config_path, config[key]))
    mr_config_path = resolve(config_path, config["mr_config"])
    mr_config = read_json(mr_config_path)
    source_cases = resolve(mr_config_path, mr_config["source_cases"])
    suite_manifest_path = source_cases.parent / "suite_manifest.json"
    if not source_cases.is_file() or not suite_manifest_path.is_file():
        raise FileNotFoundError(source_cases if not source_cases.is_file() else suite_manifest_path)
    suites = read_json(suite_manifest_path)
    evaluation_suites = [item for item in suites if item.get("split") == "evaluation"]
    expected_suites = int(config.get("expected_evaluation_suites", 10))
    cases_per_suite = int(config.get("cases_per_suite", 100))
    if len(evaluation_suites) != expected_suites:
        raise ValueError(f"Expected {expected_suites} evaluation suites; found {len(evaluation_suites)}")
    if any(int(item.get("case_count", -1)) != cases_per_suite for item in evaluation_suites):
        raise ValueError(f"Every evaluation suite must contain {cases_per_suite} cases")
    write_inventory(config_path, inventory)
    print(json.dumps({
        "environment": config["environment"], "status": "ready",
        "evaluation_mutants": len(inventory), "DeepMutation": 80, "muPRL": 40,
        "evaluation_suites": expected_suites,
        "cases_per_suite": cases_per_suite,
        "evaluation_mode": evaluation_mode,
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Section 4.2 MRs using Sections 6.4/6.5 mutation score")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=["inventory", "original", "mutants", "summarize", "all"], default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-mutants", type=int)
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be positive")
    config_path = arguments.config.resolve()
    if arguments.stage in {"inventory", "all"}:
        validate_only(config_path)
    if arguments.stage in {"original", "all"}:
        collect_original(config_path)
    if arguments.stage in {"mutants", "all"}:
        collect_mutants(config_path, arguments.workers, arguments.limit_mutants)
    if arguments.stage in {"summarize", "all"}:
        if arguments.limit_mutants:
            raise ValueError("Cannot summarize a limited mutant subset")
        result = summarize(config_path)
        print(json.dumps({
            "environment": result["environment"],
            "original_zero_false_positives": result["original_zero_false_positives"],
            "environment_average_mutation_score": result["environment_average_mutation_score"],
        }, indent=2))


if __name__ == "__main__":
    main()
