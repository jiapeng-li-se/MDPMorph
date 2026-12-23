"""Resumable persistent-model pipeline shared by all three search methods."""

from __future__ import annotations

import argparse
import concurrent.futures
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import uuid

from mdpmorph_evaluation.pipeline import build_inventory
from mdpmorph_mrs.core import RELATION_IDS
from mdpmorph_mrs.runner import file_sha256, read_json

from .sa_pipeline import atomic_json, inventory, resolve, selected_relations, summarize


def _method(config: dict[str, Any], root: Path) -> str:
    if config.get("method"):
        return str(config["method"])
    return "Random" if root.name == "random_baseline" else "SA-TCG"


def build_search_inventory(config: dict[str, Any], config_path: Path
                           ) -> list[dict[str, Any]]:
    """Build an inventory without allowing tuning mutants into evaluation.

    The normal path delegates to the established evaluation inventory.  The
    optional ``threshold_train`` path contains only model-level mutants whose
    manifest explicitly assigns that split; it is intended solely for SA-TCG
    parameter selection.
    """
    split = str(config.get("search_mutant_split", "evaluation"))
    evaluation_config = resolve(config_path.parent, config["evaluation_config"])
    if split == "evaluation":
        prevalidated = config.get("prevalidated_inventory")
        if prevalidated:
            manifest_path = resolve(config_path.parent, prevalidated)
            manifest = read_json(manifest_path)
            expected_environment = str(config["environment"])
            if str(manifest.get("environment")) != expected_environment:
                raise ValueError(
                    f"Inventory environment mismatch: {manifest_path} declares "
                    f"{manifest.get('environment')}, expected {expected_environment}")
            if str(manifest.get("split", "evaluation")) != "evaluation":
                raise ValueError(f"Inventory is not an evaluation split: {manifest_path}")
            inventory = list(manifest.get("mutants", []))
            declared = int(manifest.get("total_mutants", len(inventory)))
            if declared != len(inventory) or len(inventory) != 120:
                raise ValueError(
                    f"Prevalidated inventory must contain 120 mutants; found "
                    f"{len(inventory)} in {manifest_path}")
            required = {"mutant_id", "family", "operator", "policy_kind",
                        "model", "sha256"}
            for item in inventory:
                missing = required - set(item)
                if missing:
                    raise ValueError(
                        f"Inventory entry {item.get('mutant_id')} lacks {sorted(missing)}")
                if not Path(item["model"]).is_file():
                    raise FileNotFoundError(item["model"])
                if len(str(item["sha256"])) != 64:
                    raise ValueError(
                        f"Invalid SHA-256 for {item['mutant_id']} in {manifest_path}")
            return inventory
        return build_inventory(evaluation_config)
    if split != "threshold_train":
        raise ValueError("search_mutant_split must be evaluation or threshold_train")
    evaluation = read_json(evaluation_config)
    manifest_path = resolve(evaluation_config.parent,
                            evaluation["model_level_manifest"])
    manifest = read_json(manifest_path)
    inventory = []
    for item in manifest.get("mutants", []):
        if item.get("split") != "threshold_train":
            continue
        model = (manifest_path.parent / item["path"]).resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
        actual_hash = file_sha256(model)
        if item.get("sha256") and item["sha256"] != actual_hash:
            raise ValueError(f"Model hash mismatch: {model}")
        inventory.append({
            "mutant_id": str(item["id"]),
            "family": "DeepMutation",
            "operator": str(item.get("operator", "unknown")),
            "mutation_level": None,
            "policy_kind": "model_mutant",
            "model": str(model),
            "sha256": actual_hash,
            "source_id": item.get("source_id"),
        })
    if not inventory:
        raise ValueError("No threshold_train model-level mutants were found")
    return sorted(inventory, key=lambda item: (item["operator"], item["mutant_id"]))


def select_mutants(config: dict[str, Any], mutants: list[dict[str, Any]]
                   ) -> list[dict[str, Any]]:
    """Apply the pre-registered operator/level-stratified mutant sample."""
    settings = config.get("mutant_selection", {})
    mode = str(settings.get("mode", "all"))
    if mode == "all":
        return list(mutants)
    if mode != "stratified_operator_level":
        raise ValueError(f"Unknown mutant_selection.mode: {mode}")
    deep_count = int(settings.get("deepmutation_per_operator", 2))
    muprl_count = int(settings.get("muprl_per_operator_level", 1))
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for mutant in mutants:
        family = str(mutant["family"])
        operator = str(mutant["operator"])
        level = ("all" if family == "DeepMutation"
                 else str(mutant.get("mutation_level")))
        groups.setdefault((family, operator, level), []).append(mutant)
    selected: list[dict[str, Any]] = []
    for key in sorted(groups):
        family = key[0]
        count = deep_count if family == "DeepMutation" else muprl_count
        candidates = sorted(groups[key], key=lambda item: item["mutant_id"])
        if len(candidates) < count:
            raise ValueError(
                f"Stratum {key} contains {len(candidates)} mutants, needs {count}")
        selected.extend(candidates[:count])
    expected = settings.get("expected_count")
    if expected is not None and len(selected) != int(expected):
        raise ValueError(
            f"Stratified selection produced {len(selected)} mutants, "
            f"expected {expected}")
    return selected


def _resume_signature(expected: dict[str, Any]) -> str:
    """Return a stable signature for one configured search job."""
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _valid_result_payload(payload: dict[str, Any],
                          expected: dict[str, Any]) -> bool:
    """Validate enough metadata to avoid mixing incompatible resumed runs."""
    resources = payload.get("resource_usage", {})
    if (resources.get("schema_version") != 1
            or not isinstance(resources.get("workload"), dict)):
        return False
    comparisons = {
        "environment": payload.get("environment"),
        "relation": payload.get("relation"),
        "seed": payload.get("seed"),
        "budget": payload.get("budget_candidate_pairs",
                              payload.get("parameters", {}).get(
                                  "evaluation_budget")),
        "model_sha256": payload.get("model", {}).get("sha256"),
        "mr_config_sha256": payload.get("mr_config_sha256"),
        "rules_sha256": payload.get("rules_sha256"),
        "source_cases_sha256": payload.get("source_cases_sha256"),
    }
    for key, actual in comparisons.items():
        if actual is None or str(actual) != str(expected[key]):
            return False
    declared_method = payload.get("method")
    if declared_method is not None and str(declared_method) != expected["method"]:
        return False
    executed = payload.get("executed_candidate_pairs", payload.get("evaluations"))
    if not isinstance(executed, int) or not 1 <= executed <= int(expected["budget"]):
        return False
    found = bool(payload.get("found"))
    iff = payload.get("IFF_candidate_pairs")
    if found and (not isinstance(iff, int) or iff != executed):
        return False
    if not found and expected.get("time_budget_seconds") is None:
        if executed != int(expected["budget"]):
            return False
    workload_pairs = resources["workload"].get("candidate_pairs")
    if workload_pairs is not None and int(workload_pairs) != executed:
        return False
    if expected["method"] == "GlobalRandom":
        if bool(payload.get("sampling_with_replacement")) != bool(
                expected.get("sampling_with_replacement")):
            return False
        if payload.get("sampling_stratum_filter") != expected.get(
                "sampling_stratum"):
            return False
    return True


def _large_result_envelope(path: Path) -> dict[str, Any] | None:
    """Read completion metadata without parsing a large per-step history."""
    head_size, tail_size = 65536, 262144
    with path.open("rb") as handle:
        head = handle.read(head_size)
        handle.seek(max(0, path.stat().st_size - tail_size))
        tail = handle.read(tail_size)
    if not head.lstrip().startswith(b"{") or not tail.rstrip().endswith(b"}"):
        return None
    text = (head + b"\n" + tail).decode("utf-8", errors="replace")

    def scalar(name: str, default: Any = None) -> Any:
        pattern = (rf'"{re.escape(name)}"\s*:\s*'
                   r'(null|true|false|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|'
                   r'"(?:\\.|[^"\\])*")')
        matches = re.findall(pattern, text)
        return json.loads(matches[-1]) if matches else default

    model_matches = re.findall(
        r'"model"\s*:\s*\{.*?"sha256"\s*:\s*"([0-9a-fA-F]{64})"',
        text, flags=re.DOTALL)
    model_sha = model_matches[-1] if model_matches else None
    return {
        "method": scalar("method"),
        "environment": scalar("environment"),
        "relation": scalar("relation"),
        "seed": scalar("seed"),
        "budget_candidate_pairs": scalar("budget_candidate_pairs"),
        "found": scalar("found"),
        "IFF_candidate_pairs": scalar("IFF_candidate_pairs"),
        "executed_candidate_pairs": scalar("executed_candidate_pairs"),
        "sampling_with_replacement": scalar("sampling_with_replacement"),
        "sampling_stratum_filter": scalar("sampling_stratum_filter"),
        "model": {"sha256": model_sha},
        "mr_config_sha256": scalar("mr_config_sha256"),
        "rules_sha256": scalar("rules_sha256"),
        "source_cases_sha256": scalar("source_cases_sha256"),
        "resource_usage": {
            "schema_version": scalar("schema_version"),
            "workload": {"candidate_pairs": scalar("candidate_pairs")},
        },
    }


def _complete_result(path: Path,
                     expected: dict[str, Any] | None = None) -> bool:
    if not path.is_file():
        return False
    marker = path.parent / "completion.json"
    signature = _resume_signature(expected) if expected is not None else None
    try:
        stat = path.stat()
        if marker.is_file() and signature is not None:
            indexed = read_json(marker)
            return bool(
                indexed.get("schema_version") == 1
                and indexed.get("resume_signature") == signature
                and int(indexed.get("result_size_bytes", -1)) == stat.st_size
                and int(indexed.get("result_mtime_ns", -1)) == stat.st_mtime_ns
            )
        payload = (_large_result_envelope(path)
                   if stat.st_size > 262144 else read_json(path))
        if payload is None:
            return False
        if expected is None:
            resources = payload.get("resource_usage", {})
            return (resources.get("schema_version") == 1
                    and isinstance(resources.get("workload"), dict))
        if not _valid_result_payload(payload, expected):
            return False
        # Index legacy results once. Subsequent resumes inspect this small
        # marker instead of repeatedly parsing a potentially large history.
        atomic_json(marker, {
            "schema_version": 1,
            "resume_signature": signature,
            "result_size_bytes": stat.st_size,
            "result_mtime_ns": stat.st_mtime_ns,
            "method": expected["method"],
            "environment": expected["environment"],
            "relation": expected["relation"],
            "seed": expected["seed"],
            "budget_candidate_pairs": expected["budget"],
        })
        return True
    except Exception:
        return False


def _preserve_incomplete(output: Path) -> Path:
    """Move an incomplete run aside, with a clear active-writer diagnosis."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # Include the process ID and a random token.  The previous second-level
    # name could be selected by two pipelines at once before either process
    # created it, causing shutil.move to treat the first destination as a
    # container and fail with a nested "already exists" path.
    preserved = output.with_name(
        output.name + f".incomplete_{stamp}_p{os.getpid()}_"
        f"{uuid.uuid4().hex[:8]}")
    last_error: PermissionError | None = None
    for _ in range(5):
        try:
            output.rename(preserved)
            return preserved
        except PermissionError as error:
            last_error = error
            time.sleep(1.0)
        except FileNotFoundError as error:
            raise RuntimeError(
                f"Incomplete output disappeared while it was being preserved: "
                f"{output}. Another copy of this search pipeline is operating "
                f"on the same output directory. Stop the duplicate process and "
                f"rerun; completed result.json files will be skipped.") from error
    raise RuntimeError(
        f"Cannot preserve incomplete output because another search process is "
        f"still writing it: {output}. Stop the older/duplicate search process "
        f"and rerun the same command; completed result.json files will be skipped."
    ) from last_error


@contextmanager
def _exclusive_output_lock(output_root: Path):
    """Prevent duplicate pipelines from writing the same method output tree."""
    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / ".batch_pipeline.lock"
    handle = lock_path.open("a+b")
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(
                    f"Another search pipeline is already using {output_root}. "
                    f"Let it finish or stop that duplicate process before "
                    f"resuming this method.") from error
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(),
                            fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(
                    f"Another search pipeline is already using {output_root}. "
                    f"Let it finish or stop that duplicate process before "
                    f"resuming this method.") from error
        yield
    finally:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


def _experiment_unlocked(config_path: Path, workers: int,
                         limit_mutants: int | None, run_limit: int | None,
                         relation_argument: str) -> None:
    config = read_json(config_path)
    root = config_path.parent
    method = _method(config, root)
    mr_config = resolve(root, config["mr_config"])
    rules_path = resolve(root, config["rules"])
    source_cases = resolve(root, config["source_cases"])
    rules = read_json(rules_path)["rules"]
    active = {relation for relation in RELATION_IDS
              if rules[relation].get("active", True)}
    relations = selected_relations(relation_argument, active)
    all_mutants = build_search_inventory(config, config_path)
    mutants = select_mutants(config, all_mutants)
    if limit_mutants:
        mutants = mutants[:limit_mutants]
    configured_runs = int(config.get("independent_runs", 10))
    run_count = min(configured_runs, run_limit) if run_limit else configured_runs
    budget = int(config.get("candidate_budget", 1000))
    output_root = resolve(root, config.get("output_root", "output"))
    logs_root = resolve(root, config.get("logs_root", "logs"))
    seed_base = int(config.get("seed_base", 930000))
    case_split = str(config.get("case_split", "evaluation"))
    if case_split not in {"threshold_train", "evaluation"}:
        raise ValueError("case_split must be threshold_train or evaluation")
    mutant_split = str(config.get("search_mutant_split", "evaluation"))
    if mutant_split == "evaluation" and case_split != "evaluation":
        raise ValueError("Evaluation mutants must use evaluation source cases")
    parameters = config.get("algorithm_parameters",
                            config.get("sa_parameters", {}))
    parameters_by_relation = config.get("sa_parameters_by_relation", {})
    input_hashes = {
        "mr_config_sha256": file_sha256(mr_config),
        "rules_sha256": file_sha256(rules_path),
        "source_cases_sha256": file_sha256(source_cases),
    }
    manifest_root = logs_root / "_batch_manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    atomic_json(output_root / "selection_manifest.json", {
        "profile": config.get("experiment_profile", "default"),
        "environment": config["environment"],
        "method": method,
        "available_mutants": len(all_mutants),
        "selected_mutants": len(mutants),
        "mutant_selection": config.get("mutant_selection", {"mode": "all"}),
        "candidate_budget": budget,
        "independent_runs": run_count,
        "relations": relations,
        "search_mutant_split": mutant_split,
        "case_split": case_split,
        "mutants": mutants,
    })
    tasks = []

    for mutant_index, mutant in enumerate(mutants):
        jobs = []
        for relation in relations:
            relation_index = RELATION_IDS.index(relation)
            for run_index in range(run_count):
                seed = seed_base + relation_index * 10000 + mutant_index * 100 + run_index
                run_id = f"run_{run_index + 1:02d}_seed{seed}"
                output = (output_root / "data" / mutant["mutant_id"]
                          / relation / run_id)
                result_path = output / "result.json"
                effective_parameters = dict(parameters)
                effective_parameters.update(dict(
                    parameters_by_relation.get(relation, {})))
                expected = {
                    "method": method,
                    "environment": str(config["environment"]),
                    "relation": relation,
                    "seed": seed,
                    "budget": budget,
                    "model_sha256": str(mutant["sha256"]),
                    **input_hashes,
                    "case_split": case_split,
                    "sampling_stratum": config.get("sampling_stratum"),
                    "sampling_with_replacement": bool(
                        config.get("sampling_with_replacement", False)),
                    "time_budget_seconds": config.get("time_budget_seconds"),
                    "algorithm_parameters": effective_parameters,
                }
                if _complete_result(result_path, expected):
                    continue
                if output.exists():
                    preserved = _preserve_incomplete(output)
                    print(f"PRESERVED incomplete output as {preserved}", flush=True)
                jobs.append({"relation": relation, "seed": seed,
                             "output": str(output)})
        if not jobs:
            print(f"SKIP COMPLETE {method} {mutant['mutant_id']}", flush=True)
            continue
        manifest = {
            "schema_version": 1, "method": method,
            "mutant_id": mutant["mutant_id"], "model": mutant["model"],
            "policy_kind": mutant["policy_kind"],
            "config": str(mr_config), "rules": str(rules_path),
            "source_cases": str(source_cases), "budget": budget,
            "case_split": case_split,
            "sampling_stratum": config.get("sampling_stratum"),
            "sampling_with_replacement": bool(
                config.get("sampling_with_replacement", False)),
            "time_budget_seconds": config.get("time_budget_seconds"),
            "parameters": parameters, "jobs": jobs,
            "parameters_by_relation": parameters_by_relation,
        }
        manifest_path = manifest_root / f"{mutant['mutant_id']}.json"
        atomic_json(manifest_path, manifest)
        log = logs_root / "batch" / f"{mutant['mutant_id']}.log"
        tasks.append((mutant["mutant_id"], manifest_path, log, len(jobs)))

    def execute(task) -> None:
        mutant_id, manifest_path, log, job_count = task
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", "-m", "search_baselines.batch_runner",
                   "--manifest", str(manifest_path)]
        print(f"BATCH {method} {mutant_id}: load once, {job_count} searches",
              flush=True)
        environment = os.environ.copy()
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        attempts = max(1, int(config.get("batch_retry_attempts", 3)))
        log.write_text("", encoding="utf-8")
        transient_markers = (
            "Could not allocate memory", "WinError 1455",
            "page file is too small", "paging file is too small",
        )
        for attempt in range(1, attempts + 1):
            with log.open("a", encoding="utf-8") as handle:
                handle.write(f"\n=== attempt {attempt}/{attempts} ===\n")
                handle.flush()
                process = subprocess.run(command, stdout=handle,
                                         stderr=subprocess.STDOUT,
                                         text=True, env=environment)
            if process.returncode == 0:
                return
            detail = "\n".join(log.read_text(
                encoding="utf-8", errors="replace").splitlines()[-80:])
            transient = any(marker.lower() in detail.lower()
                            for marker in transient_markers)
            if transient and attempt < attempts:
                delay = float(config.get("batch_retry_delay_seconds", 15.0))
                print(f"RETRY {method} {mutant_id} after transient memory "
                      f"failure ({attempt}/{attempts})", flush=True)
                time.sleep(max(0.0, delay))
                continue
            raise RuntimeError(
                f"Batch failed: {method} {mutant_id}; see {log}\n{detail}")

    print(json.dumps({"method": method, "mutants": len(mutants),
                      "pending_model_batches": len(tasks),
                      "model_load_strategy": "once per mutant",
                      "workers": workers}, indent=2), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def experiment(config_path: Path, workers: int, limit_mutants: int | None,
               run_limit: int | None, relation_argument: str) -> None:
    config = read_json(config_path)
    output_root = resolve(config_path.parent,
                          config.get("output_root", "output"))
    with _exclusive_output_lock(output_root):
        _experiment_unlocked(config_path, workers, limit_mutants, run_limit,
                             relation_argument)


def profile_inventory(config_path: Path) -> None:
    """Report the inventory after applying the configured sampling profile."""
    config = read_json(config_path)
    root = config_path.parent
    available = build_search_inventory(config, config_path)
    selected = select_mutants(config, available)
    by_family: dict[str, int] = {}
    by_operator: dict[str, int] = {}
    for mutant in selected:
        family = str(mutant["family"])
        operator = f'{family}:{mutant["operator"]}'
        by_family[family] = by_family.get(family, 0) + 1
        by_operator[operator] = by_operator.get(operator, 0) + 1
    print(json.dumps({
        "environment": config["environment"],
        "method": _method(config, root),
        "profile": config.get("experiment_profile", "default"),
        "status": "ready",
        "available_mutants": len(available),
        "selected_mutants": len(selected),
        "candidate_budget": int(config.get("candidate_budget", 1000)),
        "independent_runs": int(config.get("independent_runs", 10)),
        "by_family": by_family,
        "by_operator": dict(sorted(by_operator.items())),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Persistent-model pipeline for Random, SimpleGA, and SA-TCG")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=["inventory", "run", "summarize"],
                        required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-mutants", type=int)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--relations", default="all")
    args = parser.parse_args()
    path = args.config.resolve()
    if args.stage == "inventory":
        profile_inventory(path)
    elif args.stage == "run":
        experiment(path, args.workers, args.limit_mutants,
                   args.runs, args.relations)
    else:
        summarize(path)


if __name__ == "__main__":
    main()
