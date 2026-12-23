"""Enrich reset-state MR suites with reachable states from original-agent trajectories."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from generate_mr_test_cases import normalized_features, read_json, write_json


def trajectory_parts(data: Any) -> dict[str, np.ndarray]:
    if "obs_observation" in data.files:
        return {key[4:]: np.asarray(data[key], dtype=np.float32) for key in sorted(data.files) if key.startswith("obs_")}
    result = {"observation": np.asarray(data["observation"], dtype=np.float32)}
    for key in ("achieved_goal", "desired_goal"):
        if key in data.files:
            result[key] = np.asarray(data[key], dtype=np.float32)
    return result


def greedy_select(features: np.ndarray, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.int64)
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = int(np.argmax(np.linalg.norm(features, axis=1)))
    minimum = np.sum((features - features[chosen[0]]) ** 2, axis=1)
    minimum[chosen[0]] = -1.0
    for position in range(1, count):
        chosen[position] = int(np.argmax(minimum))
        distance = np.sum((features - features[chosen[position]]) ** 2, axis=1)
        minimum = np.minimum(minimum, distance)
        minimum[chosen[position]] = -1.0
    return chosen


def choose_split(pool: dict[str, np.ndarray], target: int, suite_count: int, rng: np.random.Generator) -> np.ndarray:
    flat = pool["flat"]
    normalized, _ = normalized_features(flat)
    available = np.ones(len(flat), dtype=bool)
    random_total = suite_count * 50
    reset_random = np.flatnonzero((pool["source_type"] == "reset") & (pool["original_stratum"] == "random"))
    trajectory_random = np.flatnonzero(pool["source_type"] == "trajectory")
    reset_count = min(random_total // 2, len(reset_random))
    trajectory_count = random_total - reset_count
    if len(trajectory_random) < trajectory_count:
        trajectory_count = len(trajectory_random)
        reset_count = random_total - trajectory_count
    random_indices = np.concatenate([
        rng.choice(reset_random, reset_count, replace=False),
        rng.choice(trajectory_random, trajectory_count, replace=False),
    ])
    available[random_indices] = False

    boundary_total = suite_count * 30
    absolute = np.abs(normalized)
    top_dimensions = max(1, min(4, flat.shape[1]))
    score = np.partition(absolute, -top_dimensions, axis=1)[:, -top_dimensions:].mean(axis=1)
    order = np.argsort(score)[::-1]
    boundary_indices = order[available[order]][:boundary_total]
    available[boundary_indices] = False

    diversity_total = suite_count * 20
    remaining = np.flatnonzero(available)
    local = greedy_select(normalized[remaining], diversity_total)
    diversity_indices = remaining[local]
    result = np.concatenate([random_indices, boundary_indices, diversity_indices])
    labels = np.concatenate([
        np.full(random_total, "random", dtype="U10"),
        np.full(boundary_total, "boundary", dtype="U10"),
        np.full(diversity_total, "diversity", dtype="U10"),
    ])
    assert len(result) == target
    pool["selected_labels"] = labels
    return result


def build_pool(config_path: Path, split_name: str, reset_data: Any, rng: np.random.Generator) -> dict[str, np.ndarray]:
    config = read_json(config_path)
    root = config_path.parent
    trajectory_dir = (root / config["trajectory_directory"]).resolve()
    files = sorted(trajectory_dir.glob("episode_*.npz"))
    cutoff = int(len(files) * 0.8)
    files = files[:cutoff] if split_name == "threshold_train" else files[cutoff:]
    split_mask = reset_data["split"] == split_name
    part_keys = sorted(key[5:] for key in reset_data.files if key.startswith("obs__"))

    reset_parts = {key: np.asarray(reset_data[f"obs__{key}"][split_mask], dtype=np.float32) for key in part_keys}
    rows: list[dict[str, Any]] = []
    minimum_future_steps = int(config.get("minimum_future_steps", 2))
    if minimum_future_steps < 2:
        raise ValueError("minimum_future_steps must be at least 2 because MR2 requires i > j")
    for file_path in files:
        with np.load(file_path) as trajectory:
            parts = trajectory_parts(trajectory)
            if sorted(parts) != part_keys:
                raise RuntimeError(f"Observation keys differ in {file_path}: {sorted(parts)} != {part_keys}")
            seed = int(np.asarray(trajectory["seed"]).item())
            observation_length = min(value.shape[0] for value in parts.values())
            if "action" not in trajectory.files:
                raise RuntimeError(f"Trajectory has no actions: {file_path}")
            action_length = len(trajectory["action"])
            # A source observation at step s has action_length-s recorded future
            # transitions.  MR2 needs at least two rewards to admit i > j, so
            # terminal and near-terminal observations are not valid MR2 sources.
            replayable_length = max(0, action_length - minimum_future_steps + 1)
            length = min(observation_length, replayable_length)
            relative = os.path.relpath(file_path, root)
            for step in range(length):
                rows.append({"parts": {key: parts[key][step].reshape(-1) for key in part_keys},
                             "seed": seed, "trajectory_file": relative, "trajectory_step": step})

    maximum_trajectory = 8000 if split_name == "threshold_train" else 2000
    if len(rows) > maximum_trajectory:
        keep = rng.choice(len(rows), maximum_trajectory, replace=False)
        rows = [rows[int(index)] for index in keep]
    trajectory_parts_arrays = {
        key: np.stack([row["parts"][key] for row in rows]).astype(np.float32) for key in part_keys
    }
    parts = {key: np.concatenate([reset_parts[key], trajectory_parts_arrays[key]], axis=0) for key in part_keys}
    reset_count = int(split_mask.sum())
    flat = np.concatenate([parts[key] for key in part_keys], axis=1)
    return {
        "flat": flat,
        **{f"part__{key}": value for key, value in parts.items()},
        "source_type": np.concatenate([np.full(reset_count, "reset", dtype="U10"),
                                       np.full(len(rows), "trajectory", dtype="U10")]),
        "original_stratum": np.concatenate([reset_data["sampling_stratum"][split_mask].astype("U10"),
                                             np.full(len(rows), "trajectory", dtype="U10")]),
        "reset_seed": np.concatenate([reset_data["reset_seed"][split_mask].astype(np.int64),
                                      np.asarray([row["seed"] for row in rows], dtype=np.int64)]),
        "trajectory_file": np.concatenate([np.full(reset_count, "", dtype="U260"),
                                           np.asarray([row["trajectory_file"] for row in rows], dtype="U260")]),
        "trajectory_step": np.concatenate([np.full(reset_count, -1, dtype=np.int32),
                                           np.asarray([row["trajectory_step"] for row in rows], dtype=np.int32)]),
    }


def arrange(indices: np.ndarray, labels: np.ndarray, suite_start: int, suite_count: int,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    groups = {label: np.flatnonzero(labels == label) for label in ("random", "boundary", "diversity")}
    for group in groups.values():
        rng.shuffle(group)
    offsets = {key: 0 for key in groups}
    ordered: list[int] = []
    suites: list[int] = []
    for suite in range(suite_start, suite_start + suite_count):
        positions: list[int] = []
        for label, count in (("random", 50), ("boundary", 30), ("diversity", 20)):
            start, stop = offsets[label], offsets[label] + count
            positions.extend(int(x) for x in groups[label][start:stop])
            offsets[label] = stop
        rng.shuffle(positions)
        ordered.extend(positions)
        suites.extend([suite] * 100)
    order = np.asarray(ordered, dtype=np.int64)
    return indices[order], np.asarray(suites, dtype=np.int16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    root = config_path.parent
    config = read_json(config_path)
    if "trajectory_directory" not in config:
        return
    archive = root / "source_test_cases.npz"
    rng = np.random.default_rng(int(config["suite_seed"]) + 991)
    with np.load(archive) as reset_data:
        train_pool = build_pool(config_path, "threshold_train", reset_data, rng)
        eval_pool = build_pool(config_path, "evaluation", reset_data, rng)
    train_indices = choose_split(train_pool, 4000, 40, rng)
    train_labels_raw = train_pool.pop("selected_labels")
    train_label_map = {int(idx): str(label) for idx, label in zip(train_indices, train_labels_raw)}
    train_indices, train_suites = arrange(train_indices, train_labels_raw, 0, 40, rng)
    train_labels = np.asarray([train_label_map[int(idx)] for idx in train_indices], dtype="U10")

    eval_indices = choose_split(eval_pool, 1000, 10, rng)
    eval_labels_raw = eval_pool.pop("selected_labels")
    eval_label_map = {int(idx): str(label) for idx, label in zip(eval_indices, eval_labels_raw)}
    eval_indices, eval_suites = arrange(eval_indices, eval_labels_raw, 40, 10, rng)
    eval_labels = np.asarray([eval_label_map[int(idx)] for idx in eval_indices], dtype="U10")

    keys = [key for key in train_pool if key.startswith("part__")]
    combined: dict[str, np.ndarray] = {}
    for key in keys:
        combined["obs__" + key[6:]] = np.concatenate([train_pool[key][train_indices], eval_pool[key][eval_indices]])
    combined.update({
        "reset_seed": np.concatenate([train_pool["reset_seed"][train_indices], eval_pool["reset_seed"][eval_indices]]),
        "suite_id": np.concatenate([train_suites, eval_suites]),
        "split": np.concatenate([np.full(4000, "threshold_train", dtype="U16"), np.full(1000, "evaluation", dtype="U16")]),
        "sampling_stratum": np.concatenate([train_labels, eval_labels]),
        "source_type": np.concatenate([train_pool["source_type"][train_indices], eval_pool["source_type"][eval_indices]]),
        "trajectory_file": np.concatenate([train_pool["trajectory_file"][train_indices], eval_pool["trajectory_file"][eval_indices]]),
        "trajectory_step": np.concatenate([train_pool["trajectory_step"][train_indices], eval_pool["trajectory_step"][eval_indices]]),
    })
    temporary = root / "source_test_cases.enriched.tmp.npz"
    np.savez_compressed(temporary, **combined)
    os.replace(temporary, archive)

    index_path = root / "case_index.csv"
    temporary_index = root / "case_index.csv.tmp"
    with temporary_index.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "suite_id", "case_in_suite", "split", "sampling_stratum", "source_type", "reset_seed", "trajectory_file", "trajectory_step"])
        for i in range(5000):
            writer.writerow([f"case_{i:05d}", int(combined["suite_id"][i]), i % 100, combined["split"][i],
                             combined["sampling_stratum"][i], combined["source_type"][i], int(combined["reset_seed"][i]),
                             combined["trajectory_file"][i], int(combined["trajectory_step"][i])])
    os.replace(temporary_index, index_path)

    manifest = read_json(root / "manifest.json")
    flat = np.concatenate([combined[key] for key in sorted(combined) if key.startswith("obs__")], axis=1)
    q = np.quantile(flat, [0, .01, .5, .99, 1], axis=0)
    manifest["source_case_definition"] = "reachable reset states plus reachable intermediate states from held-out original-agent trajectories"
    manifest["sampling"]["trajectory_enrichment"] = True
    manifest["sampling"]["trajectory_directory"] = config["trajectory_directory"]
    manifest["sampling"]["source_type_counts"] = {
        value: int(np.sum(combined["source_type"] == value)) for value in ("reset", "trajectory")
    }
    manifest["sampling"]["trajectory_split_rule"] = "first 80% of episode files for threshold training; final 20% for evaluation"
    manifest["sampling"]["minimum_future_steps"] = int(config.get("minimum_future_steps", 2))
    manifest["sampling"]["near_terminal_states_excluded"] = True
    manifest["selected_observation_statistics"] = {
        name: [float(x) for x in row] for name, row in zip(("minimum", "q01", "median", "q99", "maximum"), q)
    }
    manifest["files"]["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    write_json(root / "manifest.json", manifest)
    print(json.dumps({"env_id": config["env_id"], "status": "trajectory_enriched", **manifest["sampling"]["source_type_counts"]}))


if __name__ == "__main__":
    main()
