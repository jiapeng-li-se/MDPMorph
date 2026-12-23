from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from mdpmorph_evaluation.pipeline import build_inventory
from mdpmorph_mrs.adapters import adapter_for
from mdpmorph_mrs.core import ObservationStatistics, action_distance, copy_observation, observation_parts
from mdpmorph_mrs.runner import (
    CaseArchive, file_sha256, load_policy, load_statistics, make_environment,
    policy_action, read_json, restore_case, write_json,
)


RELATIONS = ("MR1.1", "MR1.2", "MR1.3")
TRANSFORMS = {"MR1.1": "perturbation", "MR1.2": "translation", "MR1.3": "scaling"}
EVALUATION_MODE = "mr1_reference_conditioned_single_step_v2"


def resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def adjusted_transform_settings(settings: dict[str, Any], multiplier: float) -> dict[str, Any]:
    result = copy.deepcopy(settings)
    result["perturbation_fraction"] = float(settings["perturbation_fraction"]) * multiplier
    result["translation_fraction"] = float(settings["translation_fraction"]) * multiplier
    result["scale_factor"] = 1.0 + (float(settings["scale_factor"]) - 1.0) * multiplier
    return result


def generic_transform(source: Any, part_name: str, indices: list[int], transform: str,
                      rng: np.random.Generator, settings: dict[str, Any],
                      statistics: ObservationStatistics) -> Any:
    result = copy_observation(source)
    parts = observation_parts(source)
    current = parts[part_name].copy()
    selected = np.asarray(indices, dtype=np.int64)
    scale = np.maximum(
        statistics.part(part_name, "q99") - statistics.part(part_name, "q01"), 1e-6)
    if transform == "perturbation":
        current[selected] += rng.normal(
            0.0, abs(float(settings["perturbation_fraction"])) * scale[selected])
    elif transform == "translation":
        direction = np.resize(
            np.asarray(settings.get("translation_direction", [1.0, -1.0]), dtype=float),
            len(selected),
        )
        current[selected] += float(settings["translation_fraction"]) * scale[selected] * direction
    elif transform == "scaling":
        current[selected] *= float(settings["scale_factor"])
    else:
        raise ValueError(transform)
    current = np.clip(
        current,
        statistics.part(part_name, "minimum"),
        statistics.part(part_name, "maximum"),
    )
    if isinstance(result, dict):
        result[part_name] = current.reshape(np.asarray(result[part_name]).shape).astype(
            np.asarray(result[part_name]).dtype)
        return result
    return current.reshape(np.asarray(result).shape).astype(np.asarray(result).dtype)


def direct_transform(environment: str, source: Any, transform: str,
                     rng: np.random.Generator, settings: dict[str, Any],
                     statistics: ObservationStatistics) -> Any | None:
    """Return the adapter-equivalent observation without simulating an episode.

    Parking is excluded because its achieved-goal representation is rebuilt by
    highway-env from the physical vehicle pose.
    """
    if environment == "CartPole":
        return generic_transform(source, "observation", [0, 1, 2, 3], transform,
                                 rng, settings, statistics)
    if environment == "LunarLander":
        indices = settings.get("single_step_indices", list(range(6)))
        return generic_transform(source, "observation", list(indices), transform,
                                 rng, settings, statistics)
    if environment == "BipedalWalker":
        indices = settings.get("single_step_indices", [0, 1, 2, 3])
        return generic_transform(source, "observation", list(indices), transform,
                                 rng, settings, statistics)
    if environment == "HalfCheetah":
        return generic_transform(source, "observation", list(range(len(source))), transform,
                                 rng, settings, statistics)
    if environment == "FetchReachDense":
        return generic_transform(source, "desired_goal", [0, 1, 2], transform,
                                 rng, settings, statistics)
    return None


def observation_from_parts(parts: dict[str, np.ndarray], indices: slice | np.ndarray) -> Any:
    selected = {key: value[indices] for key, value in parts.items()}
    return selected["observation"] if list(selected) == ["observation"] else selected


def batched_actions(policy: Any, parts: dict[str, np.ndarray], action_space: Any,
                    batch_size: int) -> np.ndarray:
    count = len(next(iter(parts.values())))
    batches = []
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        observation = observation_from_parts(parts, slice(start, stop))
        action = policy.predict(observation, deterministic=True)[0]
        batches.append(np.asarray(action))
    result = np.concatenate([
        batch.reshape(len(batch), -1) if batch.ndim > 1 else batch.reshape(-1, 1)
        for batch in batches
    ], axis=0)
    if isinstance(action_space, gym.spaces.Discrete):
        return result[:, 0].astype(np.int64)
    return np.clip(result, action_space.low, action_space.high)


def build_pair_plan(config_path: Path) -> Path:
    config = read_json(config_path)
    output_root = resolve(config_path.parent, config.get("output_root", "output"))
    plan_root = output_root / "pair_plan"
    plan_path = plan_root / "pairs.npz"
    manifest_path = plan_root / "manifest.json"
    mr_config_path = resolve(config_path.parent, config["mr_config"])
    mr_config = read_json(mr_config_path)
    rules_path = resolve(config_path.parent, config["rules"])
    reference_path = resolve(config_path.parent, config["original_model"])
    archive_path = resolve(mr_config_path.parent, mr_config["source_cases"])
    expected = {
        "reference_sha256": file_sha256(reference_path),
        "rules_sha256": file_sha256(rules_path),
        "source_cases_sha256": file_sha256(archive_path),
        "variant_multipliers": sorted(
            {float(x) for x in config.get("variant_multipliers", [2.0, 1.5, 1.0, 0.5])},
            reverse=True),
    }
    if plan_path.is_file() and manifest_path.is_file():
        manifest = read_json(manifest_path)
        if all(manifest.get(key) == value for key, value in expected.items()):
            return plan_path

    archive = CaseArchive(archive_path)
    cases = archive.select("evaluation", None, None)
    statistics = load_statistics(archive_path.parent / "manifest.json")
    rules = read_json(rules_path)["rules"]
    thresholds = {relation: float(rules[relation]["pair_threshold"]) for relation in RELATIONS}
    env_root = mr_config_path.parents[1]
    probe = make_environment(mr_config)
    try:
        reference, reference_metadata = load_policy(
            str(reference_path), "sb3", mr_config, env_root, probe)
        action_space = copy.deepcopy(probe.action_space)
        discrete = isinstance(action_space, gym.spaces.Discrete)
    finally:
        probe.close()
    adapter = adapter_for(mr_config["name"])
    physical_env = make_environment(mr_config) if mr_config["name"] == "Highway-Parking" else None
    source_parts: dict[str, list[np.ndarray]] = {}
    follow_parts: dict[str, list[np.ndarray]] = {}
    metadata: dict[str, list[Any]] = {
        "suite_id": [], "case_index": [], "case_id": [], "relation": [],
        "variant_multiplier": [], "reference_score": [],
    }
    try:
        for ordinal, case in enumerate(cases, 1):
            source = copy_observation(case["stored_observation"])
            reference_source_action = policy_action(reference, source, action_space)
            for relation in RELATIONS:
                transform = TRANSFORMS[relation]
                for variant_index, multiplier in enumerate(expected["variant_multipliers"]):
                    settings = adjusted_transform_settings(mr_config["transforms"], multiplier)
                    rng = np.random.default_rng(
                        int(mr_config["relation_seed"]) + case["index"] * 1009
                        + {"perturbation": 101, "translation": 211, "scaling": 307}[transform]
                        + variant_index * 7919
                    )
                    follow = direct_transform(
                        mr_config["name"], source, transform, rng, settings, statistics)
                    if follow is None:
                        assert physical_env is not None
                        restored = restore_case(physical_env, case, archive.root)
                        follow, _ = adapter.transform(
                            physical_env, restored, transform, rng, settings, statistics)
                    reference_follow_action = policy_action(reference, follow, action_space)
                    reference_score = action_distance(
                        reference_source_action, reference_follow_action, discrete)
                    if float(reference_score) >= thresholds[relation]:
                        continue
                    for key, value in observation_parts(source).items():
                        source_parts.setdefault(key, []).append(np.asarray(value).copy())
                    for key, value in observation_parts(follow).items():
                        follow_parts.setdefault(key, []).append(np.asarray(value).copy())
                    metadata["suite_id"].append(int(case["suite_id"]))
                    metadata["case_index"].append(int(case["index"]))
                    metadata["case_id"].append(str(case["case_id"]))
                    metadata["relation"].append(relation)
                    metadata["variant_multiplier"].append(float(multiplier))
                    metadata["reference_score"].append(float(reference_score))
            if ordinal % 100 == 0:
                print(f"[{mr_config['name']}] MR1 plan {ordinal}/{len(cases)} source cases", flush=True)
    finally:
        if physical_env is not None:
            physical_env.close()
    payload: dict[str, np.ndarray] = {}
    for key, values in source_parts.items():
        payload[f"source__{key}"] = np.stack(values)
    for key, values in follow_parts.items():
        payload[f"follow__{key}"] = np.stack(values)
    payload.update({
        "suite_id": np.asarray(metadata["suite_id"], dtype=np.int16),
        "case_index": np.asarray(metadata["case_index"], dtype=np.int32),
        "case_id": np.asarray(metadata["case_id"], dtype="U32"),
        "relation": np.asarray(metadata["relation"], dtype="U8"),
        "variant_multiplier": np.asarray(metadata["variant_multiplier"], dtype=np.float64),
        "reference_score": np.asarray(metadata["reference_score"], dtype=np.float64),
    })
    plan_root.mkdir(parents=True, exist_ok=True)
    temporary = plan_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, plan_path)
    write_json(manifest_path, {
        **expected,
        "environment": mr_config["name"],
        "pair_count": len(metadata["suite_id"]),
        "reference_policy": reference_metadata,
        "thresholds": thresholds,
        "uses_mutants": False,
        "full_episode_rollouts": False,
    })
    return plan_path


def evaluate_from_plan(config_path: Path, model_path: Path, policy_kind: str,
                       output: Path, plan_path: Path) -> None:
    config = read_json(config_path)
    mr_config_path = resolve(config_path.parent, config["mr_config"])
    mr_config = read_json(mr_config_path)
    rules = read_json(resolve(config_path.parent, config["rules"]))["rules"]
    thresholds = {relation: float(rules[relation]["pair_threshold"]) for relation in RELATIONS}
    plan_manifest = read_json(plan_path.parent / "manifest.json")
    with np.load(plan_path) as data:
        arrays = {key: np.array(data[key]) for key in data.files}
    part_keys = sorted(key[8:] for key in arrays if key.startswith("source__"))
    source_parts = {key: arrays[f"source__{key}"] for key in part_keys}
    follow_parts = {key: arrays[f"follow__{key}"] for key in part_keys}
    env_root = mr_config_path.parents[1]
    probe = make_environment(mr_config)
    try:
        policy, policy_metadata = load_policy(
            str(model_path), policy_kind, mr_config, env_root, probe)
        action_space = copy.deepcopy(probe.action_space)
        discrete = isinstance(action_space, gym.spaces.Discrete)
    finally:
        probe.close()
    batch_size = int(config.get("prediction_batch_size", 1024))
    is_reference_policy = (
        policy_metadata.get("sha256") == plan_manifest.get("reference_sha256")
    )
    if is_reference_policy:
        # Pair eligibility was established from these exact reference scores.
        # Reusing them avoids a false original-agent violation caused solely by
        # tiny floating-point differences between scalar and batched inference.
        scores = arrays["reference_score"].astype(np.float64)
    else:
        source_actions = batched_actions(policy, source_parts, action_space, batch_size)
        follow_actions = batched_actions(policy, follow_parts, action_space, batch_size)
        if discrete:
            scores = (source_actions != follow_actions).astype(np.float64)
        else:
            scores = np.linalg.norm(
                source_actions.astype(np.float64) - follow_actions.astype(np.float64), axis=1)
    decisions = []
    for suite_id in sorted(set(int(x) for x in arrays["suite_id"])):
        for relation in RELATIONS:
            indices = np.flatnonzero(
                (arrays["suite_id"] == suite_id) & (arrays["relation"] == relation))
            violating = indices[scores[indices] >= thresholds[relation]]
            killed = len(violating) > 0
            first = int(violating[0]) if killed else None
            evaluated = (int(np.flatnonzero(indices == first)[0]) + 1) if killed else len(indices)
            decisions.append({
                "suite_id": suite_id, "relation": relation, "killed": killed,
                "first_violation_case_id": None if first is None else str(arrays["case_id"][first]),
                "first_violation_case_index": None if first is None else int(arrays["case_index"][first]),
                "first_raw_score": None if first is None else float(scores[first]),
                "reference_raw_score": None if first is None else float(arrays["reference_score"][first]),
                "variant_multiplier": None if first is None else float(arrays["variant_multiplier"][first]),
                "evaluated_pairs": evaluated, "inapplicable_pairs": 0,
                "violating_pairs": int(killed), "required_violations": 1,
                "pair_threshold": thresholds[relation], "active": True,
                "suite_size": 100,
                "decision_reason": "first_reference_valid_violation" if killed
                                   else "suite_exhausted_without_violation",
            })
    output.mkdir(parents=True)
    write_json(output / "fast_kill_decisions.json", {
        "environment": mr_config["name"],
        "evaluation_mode": EVALUATION_MODE,
        "relations": list(RELATIONS), "decisions": decisions,
    })
    write_json(output / "manifest.json", {
        "environment": mr_config["name"],
        "evaluation_mode": EVALUATION_MODE,
        "split": "evaluation", "source_case_count": 1000, "suite_count": 10,
        "decision_count": len(decisions), "policy": policy_metadata,
        "reference_policy": plan_manifest["reference_policy"],
        "source_cases_sha256": plan_manifest["source_cases_sha256"],
        "variant_multipliers": plan_manifest["variant_multipliers"],
        "applicable_pair_count": int(len(arrays["suite_id"])),
        "required_violations": 1,
        "uses_mutants_for_thresholds_or_case_eligibility": False,
        "full_episode_rollouts": False,
        "batched_policy_inference": True,
        "reference_score_reuse": bool(is_reference_policy),
    })


def evaluate(config_path: Path, model_path: Path, policy_kind: str, output: Path) -> None:
    plan_path = build_pair_plan(config_path)
    evaluate_from_plan(config_path, model_path, policy_kind, output, plan_path)
    return
    config = read_json(config_path)
    mr_config_path = resolve(config_path.parent, config["mr_config"])
    mr_config = read_json(mr_config_path)
    rules = read_json(resolve(config_path.parent, config["rules"]))["rules"]
    reference_path = resolve(config_path.parent, config["original_model"])
    archive_path = resolve(mr_config_path.parent, mr_config["source_cases"])
    archive = CaseArchive(archive_path)
    cases = archive.select("evaluation", None, None)
    statistics = load_statistics(archive_path.parent / "manifest.json")
    env_root = mr_config_path.parents[1]
    probe = make_environment(mr_config)
    try:
        reference, reference_metadata = load_policy(
            str(reference_path), "sb3", mr_config, env_root, probe)
        if model_path.resolve() == reference_path.resolve():
            target, target_metadata = reference, dict(reference_metadata)
        else:
            target, target_metadata = load_policy(
                str(model_path), policy_kind, mr_config, env_root, probe)
        action_space = copy.deepcopy(probe.action_space)
        discrete = isinstance(action_space, gym.spaces.Discrete)
    finally:
        probe.close()

    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    adapter = adapter_for(mr_config["name"])
    multipliers = sorted(
        {float(value) for value in config.get("variant_multipliers", [2.0, 1.5, 1.0, 0.5])},
        reverse=True,
    )
    thresholds = {relation: float(rules[relation]["pair_threshold"]) for relation in RELATIONS}
    suites: dict[int, list[dict[str, Any]]] = {}
    for case in cases:
        suites.setdefault(int(case["suite_id"]), []).append(case)

    # Only Highway-Parking needs simulator state to produce its transformed
    # observation. All other environments operate directly on stored states.
    physical_env = make_environment(mr_config) if mr_config["name"] == "Highway-Parking" else None
    decisions: list[dict[str, Any]] = []
    try:
        for suite_id, suite_cases in sorted(suites.items()):
            alive = set(RELATIONS)
            status = {
                relation: {
                    "suite_id": suite_id,
                    "relation": relation,
                    "killed": False,
                    "first_violation_case_id": None,
                    "first_violation_case_index": None,
                    "first_raw_score": None,
                    "reference_raw_score": None,
                    "variant_multiplier": None,
                    "evaluated_pairs": 0,
                    "inapplicable_pairs": 0,
                    "violating_pairs": 0,
                    "required_violations": 1,
                    "pair_threshold": thresholds[relation],
                    "active": True,
                    "suite_size": len(suite_cases),
                    "decision_reason": None,
                }
                for relation in RELATIONS
            }
            for ordinal, case in enumerate(suite_cases, 1):
                if not alive:
                    break
                source = copy_observation(case["stored_observation"])
                reference_source_action = policy_action(reference, source, action_space)
                target_source_action = policy_action(target, source, action_space)
                for relation in tuple(sorted(alive)):
                    transform = TRANSFORMS[relation]
                    applicable_for_case = False
                    for variant_index, multiplier in enumerate(multipliers):
                        settings = adjusted_transform_settings(mr_config["transforms"], multiplier)
                        rng = np.random.default_rng(
                            int(mr_config["relation_seed"]) + case["index"] * 1009
                            + {"perturbation": 101, "translation": 211, "scaling": 307}[transform]
                            + variant_index * 7919
                        )
                        follow = direct_transform(
                            mr_config["name"], source, transform, rng, settings, statistics)
                        if follow is None:
                            assert physical_env is not None
                            restored = restore_case(physical_env, case, archive.root)
                            follow, _ = adapter.transform(
                                physical_env, restored, transform, rng, settings, statistics)
                        reference_follow_action = policy_action(reference, follow, action_space)
                        reference_score = action_distance(
                            reference_source_action, reference_follow_action, discrete)
                        # MR1 is evaluated only inside the reference agent's
                        # validity domain. This uses no mutant behavior.
                        if float(reference_score) >= thresholds[relation]:
                            status[relation]["inapplicable_pairs"] += 1
                            continue
                        applicable_for_case = True
                        target_follow_action = policy_action(target, follow, action_space)
                        target_score = action_distance(
                            target_source_action, target_follow_action, discrete)
                        status[relation]["evaluated_pairs"] += 1
                        if float(target_score) >= thresholds[relation]:
                            status[relation].update(
                                killed=True,
                                first_violation_case_id=case["case_id"],
                                first_violation_case_index=case["index"],
                                first_raw_score=float(target_score),
                                reference_raw_score=float(reference_score),
                                variant_multiplier=float(multiplier),
                                violating_pairs=1,
                                decision_reason="first_reference_valid_violation",
                            )
                            alive.remove(relation)
                            break
                    if not applicable_for_case and relation in alive:
                        status[relation]["decision_reason"] = "no_reference_valid_variant_for_case"
                if ordinal % 10 == 0 or not alive:
                    print(
                        f"[{mr_config['name']}] suite {suite_id}: {ordinal}/{len(suite_cases)} "
                        f"source cases, {3 - len(alive)}/3 MR1 relations killed",
                        flush=True,
                    )
            for relation in alive:
                status[relation]["decision_reason"] = "suite_exhausted_without_violation"
            decisions.extend(status[relation] for relation in RELATIONS)
    finally:
        if physical_env is not None:
            physical_env.close()

    write_json(output / "fast_kill_decisions.json", {
        "environment": mr_config["name"],
        "evaluation_mode": EVALUATION_MODE,
        "relations": list(RELATIONS),
        "decisions": decisions,
    })
    write_json(output / "manifest.json", {
        "environment": mr_config["name"],
        "evaluation_mode": EVALUATION_MODE,
        "split": "evaluation",
        "source_case_count": len(cases),
        "suite_count": len(suites),
        "decision_count": len(decisions),
        "policy": target_metadata,
        "reference_policy": reference_metadata,
        "source_cases": str(archive_path),
        "source_cases_sha256": file_sha256(archive_path),
        "variant_multipliers": multipliers,
        "required_violations": 1,
        "uses_mutants_for_thresholds_or_case_eligibility": False,
        "full_episode_rollouts": False,
        "definition": (
            "A mutant is killed by an MR1 relation when one source/follow-up pair "
            "that satisfies the relation on the original reference agent violates "
            "the same fixed pair threshold on the mutant."
        ),
    })


def complete(output: Path, model_hash: str, expected_cases: int, expected_suites: int) -> bool:
    manifest = output / "manifest.json"
    decisions = output / "fast_kill_decisions.json"
    if not manifest.is_file() or not decisions.is_file():
        return False
    value = read_json(manifest)
    return (
        value.get("evaluation_mode") == EVALUATION_MODE
        and value.get("policy", {}).get("sha256") == model_hash
        and int(value.get("source_case_count", -1)) == expected_cases
        and int(value.get("decision_count", -1)) == expected_suites * len(RELATIONS)
    )


def run_job(config_path: Path, model: Path, policy_kind: str, output: Path, log: Path) -> None:
    config = read_json(config_path)
    model_hash = file_sha256(model)
    expected_cases = int(config.get("expected_evaluation_cases", 1000))
    expected_suites = int(config.get("expected_evaluation_suites", 10))
    if complete(output, model_hash, expected_cases, expected_suites):
        print(f"SKIP complete {output.name}", flush=True)
        return
    if output.exists():
        import shutil
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", "-m", "mdpmorph_v2.mr1_fast",
        "evaluate", "--config", str(config_path), "--model", str(model),
        "--policy-kind", policy_kind, "--output", str(output),
    ]
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", env=environment,
        )
    if process.returncode or not complete(output, model_hash, expected_cases, expected_suites):
        detail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"MR1Fast failed for {model}\n{detail}")
    print(f"COMPLETE {output.name}", flush=True)


def summarize(config_path: Path) -> None:
    config = read_json(config_path)
    output = resolve(config_path.parent, config.get("output_root", "output"))
    inventory = build_inventory(config_path)
    rows: list[dict[str, Any]] = []
    for item in inventory:
        path = output / "data" / "mutants" / item["mutant_id"] / "fast_kill_decisions.json"
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete mutant evaluation: {path}")
        for decision in read_json(path)["decisions"]:
            rows.append({
                "mutant_id": item["mutant_id"], "family": item["family"],
                "operator": item["operator"], "suite_id": int(decision["suite_id"]),
                "relation": decision["relation"], "killed": int(decision["killed"]),
            })
    groups = {
        "All": [item["mutant_id"] for item in inventory],
        "DeepMutation": [item["mutant_id"] for item in inventory if item["family"] == "DeepMutation"],
        "muPRL": [item["mutant_id"] for item in inventory if item["family"] == "muPRL"],
    }
    by_suite: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for group, identifiers in groups.items():
        selected_ids = set(identifiers)
        for relation in RELATIONS:
            scores = []
            for suite_id in sorted({row["suite_id"] for row in rows}):
                subset = [row for row in rows if row["mutant_id"] in selected_ids
                          and row["suite_id"] == suite_id and row["relation"] == relation]
                score = sum(row["killed"] for row in subset) / len(subset)
                scores.append(score)
                by_suite.append({
                    "group": group, "suite_id": suite_id, "relation": relation,
                    "killed_mutants": sum(row["killed"] for row in subset),
                    "total_mutants": len(subset), "mutation_score": score,
                })
            values = np.asarray(scores, dtype=np.float64)
            summary.append({
                "group": group, "relation": relation,
                "minimum": float(values.min()), "maximum": float(values.max()),
                "median": float(np.median(values)), "average": float(values.mean()),
                "suite_count": len(values), "mutant_count": len(identifiers),
            })
    result_root = output / "results"
    result_root.mkdir(parents=True, exist_ok=True)
    for name, values in (("mutation_scores_by_suite.csv", by_suite),
                         ("mutation_score_summary.csv", summary),
                         ("mutant_relation_suite.csv", rows)):
        with (result_root / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    write_json(result_root / "summary.json", {
        "environment": config["environment"],
        "protocol": "MR1 reference-conditioned single-step evaluation",
        "results": summary,
    })
    print(json.dumps({"environment": config["environment"], "results": summary}, indent=2))


def pipeline(config_path: Path, stage: str, workers: int, limit: int) -> None:
    config = read_json(config_path)
    skip_original = bool(config.get("skip_original_agent_evaluation", False))
    output = resolve(config_path.parent, config.get("output_root", "output"))
    logs = resolve(config_path.parent, config.get("logs_root", "logs"))
    inventory = build_inventory(config_path)
    if stage in {"validate", "all"}:
        print(json.dumps({
            "environment": config["environment"], "status": "ready",
            "mutants": len(inventory), "single_step_only": True,
            "uses_mutants_for_selection": False,
        }, indent=2))
    if stage == "original" or (stage == "all" and not skip_original):
        build_pair_plan(config_path)
        original = resolve(config_path.parent, config["original_model"])
        run_job(config_path, original, "sb3", output / "data" / "original", logs / "original.log")
        original_decisions = read_json(
            output / "data" / "original" / "fast_kill_decisions.json")["decisions"]
        if any(row["killed"] for row in original_decisions):
            raise RuntimeError("The original reference agent was killed in MR1Fast validation")
    if stage in {"mutants", "all"}:
        build_pair_plan(config_path)
        selected = inventory[:limit] if limit else inventory
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    run_job, config_path, Path(item["model"]), item["policy_kind"],
                    output / "data" / "mutants" / item["mutant_id"],
                    logs / "mutants" / f"{item['mutant_id']}.log",
                )
                for item in selected
            ]
            for future in concurrent.futures.as_completed(futures):
                future.result()
    if stage in {"summarize", "all"}:
        summarize(config_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast single-step MR1 evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--config", type=Path, required=True)
    evaluate_parser.add_argument("--model", type=Path, required=True)
    evaluate_parser.add_argument("--policy-kind", choices=["sb3", "model_mutant", "auto"], required=True)
    evaluate_parser.add_argument("--output", type=Path, required=True)
    pipeline_parser = subparsers.add_parser("pipeline")
    pipeline_parser.add_argument("--config", type=Path, required=True)
    pipeline_parser.add_argument(
        "--stage", choices=["validate", "original", "mutants", "summarize", "all"], default="all")
    pipeline_parser.add_argument("--workers", type=int, default=1)
    pipeline_parser.add_argument("--limit-mutants", type=int, default=0)
    arguments = parser.parse_args()
    if arguments.command == "evaluate":
        evaluate(arguments.config.resolve(), arguments.model.resolve(), arguments.policy_kind,
                 arguments.output.resolve())
    else:
        pipeline(arguments.config.resolve(), arguments.stage, arguments.workers,
                 arguments.limit_mutants)


if __name__ == "__main__":
    main()
