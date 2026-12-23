"""Generate reproducible source initial states for MDPMorph MR experiments.

The paper protocol is preserved: 50 suites x 100 source cases, with 40 suites
for threshold training and 10 held out for MR evaluation.  Selection is random
within three state-space strata and never queries mutant behavior.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def import_environment_registration(env_id: str) -> None:
    if env_id.startswith("Fetch"):
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
    if env_id.startswith("parking"):
        import highway_env  # noqa: F401


def observation_parts(observation: Any) -> dict[str, np.ndarray]:
    if isinstance(observation, dict):
        return {
            str(key): np.asarray(observation[key], dtype=np.float32).reshape(-1)
            for key in sorted(observation)
        }
    return {"observation": np.asarray(observation, dtype=np.float32).reshape(-1)}


def unique_seeds(rng: np.random.Generator, count: int) -> np.ndarray:
    values: set[int] = set()
    while len(values) < count:
        values.update(int(x) for x in rng.integers(1, 2_000_000_000, size=count - len(values)))
    return np.asarray(sorted(values), dtype=np.int64)[rng.permutation(count)]


def collect_candidates(config: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    env_id = str(config["env_id"])
    import_environment_registration(env_id)
    env = gym.make(env_id, **config.get("env_kwargs", {}))
    rng = np.random.default_rng(int(config["generation_seed"]))
    seeds = unique_seeds(rng, int(config["candidate_pool_size"]))
    accumulated: dict[str, list[np.ndarray]] = {}
    schema: dict[str, Any] = {}
    try:
        for index, seed in enumerate(seeds):
            observation, _ = env.reset(seed=int(seed))
            parts = observation_parts(observation)
            if index == 0:
                schema = {
                    key: {"shape": list(np.asarray(observation[key]).shape) if isinstance(observation, dict)
                          else list(np.asarray(observation).shape), "flat_size": int(value.size)}
                    for key, value in parts.items()
                }
                accumulated = {key: [] for key in parts}
            if set(parts) != set(accumulated):
                raise RuntimeError("Observation keys changed between resets")
            for key, value in parts.items():
                if not np.all(np.isfinite(value)):
                    raise RuntimeError(f"Non-finite observation for seed {seed}, key {key}")
                accumulated[key].append(value)
            if (index + 1) % 1000 == 0:
                print(f"[{env_id}] collected {index + 1}/{len(seeds)} candidate initial states", flush=True)
    finally:
        env.close()
    arrays = {key: np.stack(values).astype(np.float32) for key, values in accumulated.items()}
    flat = np.concatenate([arrays[key] for key in sorted(arrays)], axis=1)
    offset = 0
    for key in sorted(schema):
        schema[key]["flat_slice"] = [offset, offset + schema[key]["flat_size"]]
        offset += schema[key]["flat_size"]
    return seeds, arrays, {"parts": schema, "flat_size": offset}


def normalized_features(flat: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    q01, median, q99 = np.quantile(flat, [0.01, 0.50, 0.99], axis=0)
    scale = np.maximum(q99 - q01, 1e-6)
    normalized = np.clip((flat - median) / scale, -3.0, 3.0).astype(np.float32)
    return normalized, {"q01": q01, "median": median, "q99": q99, "scale": scale}


def select_strata(flat: np.ndarray, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(config["selection_seed"]))
    normalized, _ = normalized_features(flat)
    count = flat.shape[0]
    per_suite = config["per_suite"]
    totals = {key: int(value) * int(config["suite_count"]) for key, value in per_suite.items()}
    if sum(totals.values()) != int(config["suite_count"]) * int(config["cases_per_suite"]):
        raise ValueError("per_suite counts do not match suite_count * cases_per_suite")
    if sum(totals.values()) > count:
        raise ValueError("candidate pool is smaller than the requested output")

    available = np.ones(count, dtype=bool)
    random_indices = rng.choice(count, size=totals["random"], replace=False)
    available[random_indices] = False

    abs_normalized = np.abs(normalized)
    top_dimensions = max(1, min(4, normalized.shape[1]))
    boundary_score = np.partition(abs_normalized, -top_dimensions, axis=1)[:, -top_dimensions:].mean(axis=1)
    boundary_order = np.argsort(boundary_score)[::-1]
    boundary_indices = boundary_order[available[boundary_order]][:totals["boundary"]]
    available[boundary_indices] = False

    remaining = np.flatnonzero(available)
    diversity_count = totals["diversity"]
    diversity_indices = np.empty(diversity_count, dtype=np.int64)
    first_position = int(np.argmax(np.linalg.norm(normalized[remaining], axis=1)))
    first = int(remaining[first_position])
    diversity_indices[0] = first
    minimum_distance = np.sum((normalized[remaining] - normalized[first]) ** 2, axis=1)
    for position in range(1, diversity_count):
        choice_position = int(np.argmax(minimum_distance))
        choice = int(remaining[choice_position])
        diversity_indices[position] = choice
        distance = np.sum((normalized[remaining] - normalized[choice]) ** 2, axis=1)
        minimum_distance = np.minimum(minimum_distance, distance)
        minimum_distance[choice_position] = -1.0

    selected = np.concatenate([random_indices, boundary_indices, diversity_indices])
    labels = np.concatenate([
        np.full(len(random_indices), "random", dtype="U10"),
        np.full(len(boundary_indices), "boundary", dtype="U10"),
        np.full(len(diversity_indices), "diversity", dtype="U10"),
    ])
    return selected, labels


def arrange_suites(selected: np.ndarray, labels: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    rng = np.random.default_rng(int(config["suite_seed"]))
    suites: list[int] = []
    ordered_positions: list[int] = []
    label_positions = {label: np.flatnonzero(labels == label) for label in config["per_suite"]}
    for label in label_positions:
        rng.shuffle(label_positions[label])
    offsets = {label: 0 for label in label_positions}
    for suite_id in range(int(config["suite_count"])):
        positions: list[int] = []
        for label, count in config["per_suite"].items():
            start = offsets[label]
            stop = start + int(count)
            positions.extend(int(x) for x in label_positions[label][start:stop])
            offsets[label] = stop
        rng.shuffle(positions)
        ordered_positions.extend(positions)
        suites.extend([suite_id] * len(positions))
    order = np.asarray(ordered_positions, dtype=np.int64)
    selected[:] = selected[order]
    labels[:] = labels[order]
    return np.asarray(suites, dtype=np.int16)


def jsonable_vector(value: np.ndarray) -> list[float]:
    return [float(x) for x in np.asarray(value).reshape(-1)]


def generate(config_path: Path) -> None:
    config = read_json(config_path)
    output = config_path.parent
    output.mkdir(parents=True, exist_ok=True)
    seeds, candidates, schema = collect_candidates(config)
    flat = np.concatenate([candidates[key] for key in sorted(candidates)], axis=1)
    selected, labels = select_strata(flat, config)
    suite_ids = arrange_suites(selected, labels, config)
    split = np.where(suite_ids < int(config["threshold_suite_count"]), "threshold_train", "evaluation")
    selected_seeds = seeds[selected]
    selected_parts = {key: value[selected] for key, value in candidates.items()}
    selected_flat = flat[selected]

    archive_path = output / "source_test_cases.npz"
    temporary_archive = output / "source_test_cases.tmp.npz"
    np.savez_compressed(
        temporary_archive,
        reset_seed=selected_seeds,
        suite_id=suite_ids,
        split=split.astype("U16"),
        sampling_stratum=labels,
        **{f"obs__{key}": value for key, value in selected_parts.items()},
    )
    os.replace(temporary_archive, archive_path)

    index_path = output / "case_index.csv"
    temporary_index = output / "case_index.csv.tmp"
    with temporary_index.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "suite_id", "case_in_suite", "split", "sampling_stratum", "reset_seed"])
        for case_id in range(len(selected)):
            writer.writerow([
                f"case_{case_id:05d}", int(suite_ids[case_id]), case_id % int(config["cases_per_suite"]),
                split[case_id], labels[case_id], int(selected_seeds[case_id]),
            ])
    os.replace(temporary_index, index_path)

    q = np.quantile(selected_flat, [0.0, 0.01, 0.5, 0.99, 1.0], axis=0)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    suite_manifest = []
    for suite_id in range(int(config["suite_count"])):
        mask = suite_ids == suite_id
        suite_manifest.append({
            "suite_id": suite_id,
            "split": "threshold_train" if suite_id < int(config["threshold_suite_count"]) else "evaluation",
            "case_count": int(mask.sum()),
            "strata": {label: int(np.sum(labels[mask] == label)) for label in config["per_suite"]},
        })
    write_json(output / "suite_manifest.json", suite_manifest)
    write_json(output / "manifest.json", {
        "protocol": "MT4DRL Extension Section 6.2",
        "env_id": config["env_id"],
        "env_kwargs": config.get("env_kwargs", {}),
        "source_case_definition": "initial observation returned by env.reset(seed=reset_seed)",
        "suite_count": int(config["suite_count"]),
        "cases_per_suite": int(config["cases_per_suite"]),
        "total_cases": int(len(selected)),
        "threshold_training": {"suite_ids": [0, int(config["threshold_suite_count"]) - 1],
                               "suite_count": int(config["threshold_suite_count"]),
                               "case_count": int(np.sum(split == "threshold_train"))},
        "evaluation": {"suite_ids": [int(config["threshold_suite_count"]), int(config["suite_count"]) - 1],
                       "suite_count": int(config["suite_count"]) - int(config["threshold_suite_count"]),
                       "case_count": int(np.sum(split == "evaluation"))},
        "sampling": {
            "candidate_pool_size": int(config["candidate_pool_size"]),
            "per_suite": config["per_suite"],
            "description": "Stratified random selection: ordinary random, robust-distribution boundary, and max-min diversity states.",
            "uses_mutant_outputs": False,
            "reason": "Increase difficult-state coverage without leaking evaluation-mutant behavior into case selection.",
            "source_case_mode": config.get("source_case_mode", "reset_only"),
            "source_case_reason": config.get(
                "source_case_reason",
                "Seeded environment resets provide reproducible initial states.",
            ),
        },
        "seeds": {key: int(config[key]) for key in ("generation_seed", "selection_seed", "suite_seed")},
        "observation_schema": schema,
        "selected_observation_statistics": {
            "minimum": jsonable_vector(q[0]), "q01": jsonable_vector(q[1]),
            "median": jsonable_vector(q[2]), "q99": jsonable_vector(q[3]), "maximum": jsonable_vector(q[4]),
        },
        "files": {
            "archive": archive_path.name,
            "archive_sha256": digest,
            "case_index": index_path.name,
            "suite_manifest": "suite_manifest.json",
        },
        "follow_up_generation": "Derive follow-up initial states from each source case using the selected MR input transformation; enforce environment-specific feasibility and the recorded empirical bounds.",
    })
    print(f"[{config['env_id']}] wrote {len(selected)} cases to {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    generate(args.config.resolve())


if __name__ == "__main__":
    main()
