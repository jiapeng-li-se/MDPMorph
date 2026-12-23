from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

from mdpmorph_evaluation.pipeline import build_inventory, file_sha256, write_inventory
from mdpmorph_mrs.core import RELATION_IDS


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def resolve(config_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


def preserve_incomplete(output: Path) -> None:
    if output.exists():
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = output.with_name(output.name + f".incomplete_{stamp}")
        shutil.move(str(output), str(destination))
        print(f"PRESERVED incomplete output as {destination}", flush=True)


def complete(output: Path, model_hash: str, expected_cases: int, expected_suites: int,
             expected_mr3_eligibility_hash: str | None = None) -> bool:
    manifest_path = output / "manifest.json"
    decisions_path = output / "fast_kill_decisions.json"
    if not manifest_path.is_file() or not decisions_path.is_file():
        return False
    manifest = read_json(manifest_path)
    eligibility_hash = manifest.get("mr3_eligibility", {}).get("sha256")
    return (
        manifest.get("evaluation_mode") == "suite_k_of_n_v2"
        and manifest.get("policy", {}).get("sha256") == model_hash
        and int(manifest.get("source_case_count", -1)) == expected_cases
        and int(manifest.get("decision_count", -1)) == expected_suites * len(RELATION_IDS)
        and (expected_mr3_eligibility_hash is None
             or eligibility_hash == expected_mr3_eligibility_hash)
    )


def execute_job(mr_config: Path, rules: Path, model: Path, policy_kind: str,
                output: Path, log: Path, expected_cases: int, expected_suites: int,
                runtime_fault: str = "none", severity: float = 0.0,
                fault_seed: int = 0) -> None:
    model_hash = file_sha256(model)
    mr_payload = read_json(mr_config)
    eligibility_value = mr_payload.get("mr3_eligibility_file")
    eligibility_hash = None
    if eligibility_value:
        eligibility_path = resolve(mr_config, eligibility_value)
        if not eligibility_path.is_file():
            raise FileNotFoundError(
                f"MR3 original-agent eligibility file is missing: {eligibility_path}. "
                "Run the MR3Eligibility stage first.")
        eligibility_hash = file_sha256(eligibility_path)
    if complete(output, model_hash, expected_cases, expected_suites, eligibility_hash):
        print(f"SKIP complete {output.name}", flush=True)
        return
    preserve_incomplete(output)
    output.parent.mkdir(parents=True, exist_ok=True); log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", "-m", "mdpmorph_v2.suite_runner",
        "--config", str(mr_config), "--thresholds", str(rules),
        "--model", str(model), "--policy-kind", policy_kind,
        "--split", "evaluation", "--output", str(output),
        "--runtime-fault", runtime_fault, "--fault-severity", str(severity),
        "--fault-seed", str(fault_seed),
    ]
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "1"); environment.setdefault("MKL_NUM_THREADS", "1")
    maximum_attempts = 3
    for attempt in range(1, maximum_attempts + 1):
        if attempt > 1:
            preserve_incomplete(output)
        print(f"EVALUATE {output.name} (attempt {attempt}/{maximum_attempts})", flush=True)
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", env=environment)
            assert process.stdout is not None
            for line in process.stdout:
                handle.write(line); handle.flush()
                if " MRs killed" in line:
                    print(f"[{output.name}] {line.strip()}", flush=True)
            code = process.wait()
        if not code and complete(
                output, model_hash, expected_cases, expected_suites, eligibility_hash):
            return
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        transient_memory_failure = "Could not allocate memory" in tail
        if transient_memory_failure and attempt < maximum_attempts:
            delay = 15 * attempt
            print(
                f"RETRY {output.name}: transient MuJoCo memory allocation failure; "
                f"waiting {delay}s",
                flush=True,
            )
            time.sleep(delay)
            continue
        if code:
            raise RuntimeError(f"v2 evaluation failed for {output.name}\n{tail}")
        raise RuntimeError(f"Incomplete v2 output: {output}")


def paths(config_path: Path) -> tuple[dict[str, Any], Path, Path, Path, Path]:
    config = read_json(config_path)
    return (config, resolve(config_path, config["mr_config"]),
            resolve(config_path, config["rules"]),
            resolve(config_path, config.get("output_root", "output")),
            resolve(config_path, config.get("logs_root", "logs")))


def validate(config_path: Path) -> None:
    config, mr_config, rules, output, _ = paths(config_path)
    inventory = build_inventory(config_path)
    write_inventory(config_path, inventory)
    for item in (mr_config, rules, resolve(config_path, config["original_model"])):
        if not item.is_file():
            raise FileNotFoundError(item)
    mr_payload = read_json(mr_config)
    source = resolve(mr_config, mr_payload["source_cases"])
    if not source.is_file():
        raise FileNotFoundError(source)
    rule_payload = read_json(rules)
    if rule_payload.get("uses_mutants") is not False:
        raise ValueError("v2 suite rules must be fitted without mutants")
    output.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"environment": config["environment"], "status": "ready_v2",
                      "mutants": len(inventory), "rules": str(rules)}, indent=2))


def collect_original(config_path: Path) -> None:
    config, mr_config, rules, output, logs = paths(config_path)
    model = resolve(config_path, config["original_model"])
    execute_job(mr_config, rules, model, config.get("original_policy_kind", "sb3"),
                output / "data/original", logs / "original.log",
                int(config.get("expected_evaluation_cases", 1000)),
                int(config.get("expected_evaluation_suites", 10)))


def collect_mutants(config_path: Path, workers: int, limit: int | None,
                    allow_failed_original_gate: bool = False) -> None:
    config, mr_config, rules, output, logs = paths(config_path)
    skip_original = bool(config.get("skip_original_agent_evaluation", False))
    if not skip_original:
        assert_original_gate(config, output, allow_failed_original_gate)
    else:
        print(
            "WARNING: original-agent evaluation and false-positive gate are disabled by configuration; "
            "mutation scores must be reported without an original-agent FPR claim.",
            flush=True,
        )
    inventory = build_inventory(config_path)
    selected = inventory[:limit] if limit else inventory
    def run(item: dict[str, Any]) -> None:
        execute_job(mr_config, rules, Path(item["model"]), item["policy_kind"],
                    output / "data/mutants" / item["mutant_id"],
                    logs / "mutants" / f"{item['mutant_id']}.log",
                    int(config.get("expected_evaluation_cases", 1000)),
                    int(config.get("expected_evaluation_suites", 10)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, item) for item in selected]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def collect_runtime_faults(config_path: Path, workers: int,
                           allow_failed_original_gate: bool = False) -> None:
    config, mr_config, rules, output, logs = paths(config_path)
    assert_original_gate(config, output, allow_failed_original_gate)
    model = resolve(config_path, config["original_model"])
    jobs = config.get("runtime_faults", [])
    def run(job: dict[str, Any]) -> None:
        execute_job(mr_config, rules, model, config.get("original_policy_kind", "sb3"),
                    output / "data/runtime_faults" / job["id"],
                    logs / "runtime_faults" / f"{job['id']}.log",
                    int(config.get("expected_evaluation_cases", 1000)),
                    int(config.get("expected_evaluation_suites", 10)),
                    job["fault"], float(job.get("severity", 0.0)), int(job["seed"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def decisions(output: Path) -> list[dict[str, Any]]:
    return read_json(output / "fast_kill_decisions.json")["decisions"]


def report_original(config_path: Path) -> None:
    config, _, _, output, _ = paths(config_path)
    rows = decisions(output / "data/original")
    summary = []
    for relation in RELATION_IDS:
        selected = [row for row in rows if row["relation"] == relation]
        killed = sum(int(row["killed"]) for row in selected)
        summary.append({"relation": relation, "killed_suites": killed,
                        "suite_count": len(selected),
                        "suite_false_positive_rate": killed / len(selected),
                        "active": bool(selected[0].get("active", True))})
    result = {"environment": config["environment"], "uses_mutants": False,
              "definition": "original-agent suites killed by each fixed v2 MR rule",
              "summary": summary}
    results = output / "original_validation"
    atomic_json(results / "original_validation.json", result)
    lines = [f"# Original-agent validation: {config['environment']}", "",
             "| MR | False-positive suites | Suite FPR | Active |", "|---|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['relation']} | {row['killed_suites']}/{row['suite_count']} | {row['suite_false_positive_rate']:.4f} | {row['active']} |")
    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def assert_original_gate(config: dict[str, Any], output: Path,
                         allow_failed: bool = False) -> None:
    report = output / "original_validation/original_validation.json"
    if not report.is_file():
        raise FileNotFoundError(
            f"Run the Original and ValidateOriginal stages before evaluating faults: {report}")
    payload = read_json(report)
    maximum = int(config.get("max_original_killed_suites_per_mr", 1))
    failures = [row for row in payload["summary"]
                if row.get("active", True) and int(row["killed_suites"]) > maximum]
    if failures:
        details = ", ".join(
            f"{row['relation']}={row['killed_suites']}/{row['suite_count']}" for row in failures)
        if allow_failed:
            override = {
                "original_gate_passed": False,
                "override_used": True,
                "warning": "Mutant evaluation was explicitly allowed despite the original-agent false-positive gate.",
                "failures": failures,
            }
            atomic_json(output / "original_validation/gate_override.json", override)
            print(
                f"WARNING: original-agent false-positive gate failed ({details}); "
                "continuing because --allow-failed-original-gate was supplied.",
                flush=True,
            )
            return
        raise RuntimeError(
            f"Original-agent false-positive gate failed ({details}); do not interpret mutant scores. "
            "Preserve these held-out results and diagnose the MR/calibration design in a new experiment.")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize(config_path: Path) -> None:
    config, _, rules_path, output, _ = paths(config_path)
    rules = read_json(rules_path)["rules"]
    active_relations = [relation for relation in RELATION_IDS if rules[relation].get("active", True)]
    inactive_relations = [relation for relation in RELATION_IDS if relation not in active_relations]
    inventory = build_inventory(config_path)
    skip_original = bool(config.get("skip_original_agent_evaluation", False))
    original = [] if skip_original else decisions(output / "data/original")
    original_rows = [{
        "suite_id": int(row["suite_id"]), "relation": row["relation"],
        "active": int(row.get("active", True)),
        "killed": int(row["killed"]), "violating_pairs": int(row["violating_pairs"]),
        "required_violations": int(row["required_violations"]),
        "evaluated_pairs": int(row["evaluated_pairs"]),
        "inapplicable_pairs": int(row.get("inapplicable_pairs", 0)),
    } for row in original]
    detail, lookup = [], {}
    metadata = {item["mutant_id"]: item for item in inventory}
    for item in inventory:
        for row in decisions(output / "data/mutants" / item["mutant_id"]):
            key = (item["mutant_id"], int(row["suite_id"]), row["relation"])
            lookup[key] = bool(row["killed"])
            detail.append({
                "mutant_id": item["mutant_id"], "family": item["family"],
                "operator": item["operator"], "mutation_level": item["mutation_level"],
                "suite_id": int(row["suite_id"]), "relation": row["relation"],
                "active": int(row.get("active", True)),
                "killed": int(row["killed"]), "violating_pairs": int(row["violating_pairs"]),
                "required_violations": int(row["required_violations"]),
                "evaluated_pairs": int(row["evaluated_pairs"]),
                "inapplicable_pairs": int(row.get("inapplicable_pairs", 0)),
            })
    suite_ids = sorted({row["suite_id"] for row in detail})
    groups: dict[str, list[str]] = {
        "All": [item["mutant_id"] for item in inventory],
        "DeepMutation": [item["mutant_id"] for item in inventory if item["family"] == "DeepMutation"],
        "muPRL": [item["mutant_id"] for item in inventory if item["family"] == "muPRL"],
    }
    for operator in sorted({item["operator"] for item in inventory}):
        groups[f"operator:{operator}"] = [item["mutant_id"] for item in inventory if item["operator"] == operator]
    scores = []
    for group, ids in groups.items():
        for suite in suite_ids:
            for relation in active_relations:
                killed = sum(int(lookup[(mid, suite, relation)]) for mid in ids)
                scores.append({"group": group, "suite_id": suite, "relation": relation,
                               "killed_mutants": killed, "total_mutants": len(ids),
                               "mutation_score": killed / len(ids)})
    summary = []
    for group in groups:
        for relation in active_relations:
            vals = np.asarray([x["mutation_score"] for x in scores if x["group"] == group and x["relation"] == relation])
            summary.append({"group": group, "relation": relation, "minimum": float(vals.min()),
                            "maximum": float(vals.max()), "median": float(np.median(vals)),
                            "average": float(vals.mean()),
                            "standard_deviation": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                            "suite_count": len(vals), "mutant_count": len(groups[group])})
    runtime_rows = []
    for job in config.get("runtime_faults", []):
        path = output / "data/runtime_faults" / job["id"]
        if not path.exists():
            continue
        for row in decisions(path):
            runtime_rows.append({"fault_id": job["id"], "fault": job["fault"],
                                 "severity": job.get("severity", 0.0), "seed": job["seed"],
                                 "suite_id": int(row["suite_id"]), "relation": row["relation"],
                                 "active": int(row.get("active", True)),
                                 "killed": int(row["killed"])})
    runtime_summary = []
    runtime_groups = sorted({(row["fault"], float(row["severity"]), row["relation"])
                             for row in runtime_rows if row["active"]})
    for fault, severity, relation in runtime_groups:
        selected = [row for row in runtime_rows
                    if row["fault"] == fault and float(row["severity"]) == severity
                    and row["relation"] == relation]
        runtime_summary.append({
            "fault": fault, "severity": severity, "relation": relation,
            "killed_suite_decisions": sum(row["killed"] for row in selected),
            "total_suite_decisions": len(selected),
            "detection_rate": float(np.mean([row["killed"] for row in selected])),
        })
    original_report = None if skip_original else read_json(
        output / "original_validation/original_validation.json")
    maximum_original_kills = int(config.get("max_original_killed_suites_per_mr", 1))
    original_gate_failures = [] if original_report is None else [
        row for row in original_report["summary"]
        if row.get("active", True) and int(row["killed_suites"]) > maximum_original_kills
    ]
    override_path = output / "original_validation/gate_override.json"
    results = output / "results"
    write_csv(results / "original_suite_false_positives.csv", original_rows)
    write_csv(results / "mutant_relation_suite.csv", detail)
    write_csv(results / "mutation_scores_by_suite.csv", scores)
    write_csv(results / "mutation_score_summary.csv", summary)
    write_csv(results / "runtime_fault_detection.csv", runtime_rows)
    write_csv(results / "runtime_fault_summary.csv", runtime_summary)
    payload = {"protocol": "MDPMorph v2 suite-calibrated evaluation",
               "environment": config["environment"], "mutant_count": len(inventory),
               "active_relations": active_relations, "inactive_relations": inactive_relations,
               "original_agent_evaluated": not skip_original,
               "original_gate_passed": None if skip_original else not original_gate_failures,
               "original_gate_override_used": False if skip_original else override_path.is_file(),
               "original_gate_failures": original_gate_failures,
               "original_false_positive_suites": sum(x["killed"] for x in original_rows),
               "summary": summary, "runtime_fault_rows": len(runtime_rows),
               "runtime_fault_summary": runtime_summary}
    atomic_json(results / "mutation_scores.json", payload)
    lines = [f"# MDPMorph v2 results: {config['environment']}", "",
             f"- Mutants: {len(inventory)}", f"- Active MRs: {', '.join(active_relations) if active_relations else 'none'}",
             f"- Inactive/non-evaluable MRs: {', '.join(inactive_relations) if inactive_relations else 'none'}",
             f"- Original agent evaluated: {payload['original_agent_evaluated']}",
             f"- Original-agent gate passed: {payload['original_gate_passed']}",
             f"- Original-agent gate override used: {payload['original_gate_override_used']}",
             f"- Original false-positive suite decisions: {payload['original_false_positive_suites']}", "",
             "| MR | Average MS | Median MS | SD |", "|---|---:|---:|---:|"]
    for row in summary:
        if row["group"] == "All":
            lines.append(f"| {row['relation']} | {row['average']:.4f} | {row['median']:.4f} | {row['standard_deviation']:.4f} |")
    (results / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="MDPMorph v2 evaluation pipeline")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=["inventory", "original", "original_report", "mutants", "runtime_faults", "summarize", "all"], default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-mutants", type=int)
    parser.add_argument("--allow-failed-original-gate", action="store_true",
                        help="Continue fault evaluation after recording a failed original-agent gate")
    args = parser.parse_args(); config_path = args.config.resolve()
    config = read_json(config_path)
    skip_original = bool(config.get("skip_original_agent_evaluation", False))
    if args.stage in {"inventory", "all"}: validate(config_path)
    if args.stage == "original" or (args.stage == "all" and not skip_original):
        collect_original(config_path)
    if args.stage == "original_report" or (args.stage == "all" and not skip_original):
        report_original(config_path)
    if args.stage in {"mutants", "all"}:
        collect_mutants(config_path, args.workers, args.limit_mutants,
                        args.allow_failed_original_gate)
    if args.stage in {"runtime_faults", "all"}:
        collect_runtime_faults(config_path, args.workers,
                               args.allow_failed_original_gate)
    if args.stage in {"summarize", "all"}:
        if args.limit_mutants: raise ValueError("Cannot summarize a limited mutant subset")
        summarize(config_path)


if __name__ == "__main__":
    main()
