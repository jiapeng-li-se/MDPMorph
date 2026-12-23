from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from enrich_mr_test_cases import build_pool, greedy_select
from generate_mr_test_cases import normalized_features
from mdpmorph_mrs.runner import load_policy, make_environment


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def observation_batch(pool: dict[str, np.ndarray], indices: np.ndarray | slice) -> Any:
    keys = sorted(key[6:] for key in pool if key.startswith("part__"))
    values = {key: np.asarray(pool[f"part__{key}"][indices]) for key in keys}
    return values["observation"] if keys == ["observation"] else values


def action_array(policy: Any, observations: Any) -> np.ndarray:
    actions = policy.predict(observations, deterministic=True)[0]
    return np.asarray(actions)


def candidate_pool(config_path: Path, split_name: str, reset_data: Any,
                   rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Use trajectory enrichment when replayable, otherwise seeded resets only."""
    config = read_json(config_path)
    if "trajectory_directory" in config:
        return build_pool(config_path, split_name, reset_data, rng)
    mask = np.asarray(reset_data["split"] == split_name)
    part_keys = sorted(key[5:] for key in reset_data.files if key.startswith("obs__"))
    parts = {key: np.asarray(reset_data[f"obs__{key}"][mask], dtype=np.float32) for key in part_keys}
    count = int(mask.sum())
    return {
        "flat": np.concatenate([parts[key] for key in part_keys], axis=1),
        **{f"part__{key}": value for key, value in parts.items()},
        "source_type": np.full(count, "reset", dtype="U10"),
        "original_stratum": np.asarray(reset_data["sampling_stratum"][mask], dtype="U20"),
        "reset_seed": np.asarray(reset_data["reset_seed"][mask], dtype=np.int64),
        "trajectory_file": np.full(count, "", dtype="U260"),
        "trajectory_step": np.full(count, -1, dtype=np.int32),
    }


def sensitivity_scores(pool: dict[str, np.ndarray], policy: Any, action_space: Any,
                       mutable: dict[str, list[int]], seed: int,
                       fraction: float, repeats: int, batch_size: int) -> np.ndarray:
    count = len(pool["flat"])
    scores = np.zeros(count, dtype=np.float64)
    rng = np.random.default_rng(seed)
    keys = sorted(key[6:] for key in pool if key.startswith("part__"))
    stats = {}
    for key in keys:
        values = np.asarray(pool[f"part__{key}"], dtype=np.float64)
        q01, q99 = np.quantile(values, [0.01, 0.99], axis=0)
        stats[key] = (np.maximum(q99 - q01, 1e-6), values.min(axis=0), values.max(axis=0))
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        index = np.arange(start, stop)
        base_obs = observation_batch(pool, index)
        baseline = action_array(policy, base_obs)
        local = np.zeros(stop - start, dtype=np.float64)
        for _ in range(repeats):
            changed = {key: np.array(pool[f"part__{key}"][index], copy=True) for key in keys}
            for key, dimensions in mutable.items():
                if key not in changed:
                    continue
                scale, low, high = stats[key]
                dims = np.asarray(dimensions, dtype=np.int64)
                noise = rng.normal(0.0, fraction * scale[dims], size=(len(index), len(dims)))
                changed[key][:, dims] = np.clip(changed[key][:, dims] + noise, low[dims], high[dims])
            perturbed_obs = changed["observation"] if keys == ["observation"] else changed
            perturbed = action_array(policy, perturbed_obs)
            if hasattr(action_space, "n"):
                distance = np.asarray(perturbed != baseline).reshape(-1).astype(np.float64)
            else:
                left = np.asarray(baseline, dtype=np.float64).reshape(len(index), -1)
                right = np.asarray(perturbed, dtype=np.float64).reshape(len(index), -1)
                width = np.maximum(
                    np.asarray(action_space.high, dtype=np.float64).reshape(1, -1)
                    - np.asarray(action_space.low, dtype=np.float64).reshape(1, -1), 1e-6)
                distance = np.sqrt(np.mean(np.square((left - right) / width), axis=1))
            local = np.maximum(local, distance)
        scores[index] = local
    return scores


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Return deterministic ranks in [0, 1] without using mutant outputs."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= 1:
        return np.zeros(len(values), dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64) / float(len(values) - 1)
    return ranks


def trajectory_progress(pool: dict[str, np.ndarray]) -> np.ndarray:
    """Score reachable states close to the end of an original-agent episode."""
    files = np.asarray(pool["trajectory_file"])
    steps = np.asarray(pool["trajectory_step"], dtype=np.int64)
    progress = np.zeros(len(steps), dtype=np.float64)
    for file_name in np.unique(files[files != ""]):
        mask = files == file_name
        maximum = int(np.max(steps[mask]))
        if maximum > 0:
            progress[mask] = np.maximum(steps[mask], 0) / float(maximum)
    return progress


def action_extremity(pool: dict[str, np.ndarray], policy: Any, action_space: Any,
                     batch_size: int) -> np.ndarray:
    """Measure saturation of deterministic continuous actions from the original policy."""
    count = len(pool["flat"])
    result = np.zeros(count, dtype=np.float64)
    if hasattr(action_space, "n"):
        return result
    low = np.asarray(action_space.low, dtype=np.float64).reshape(1, -1)
    high = np.asarray(action_space.high, dtype=np.float64).reshape(1, -1)
    midpoint = (low + high) / 2.0
    half_width = np.maximum((high - low) / 2.0, 1e-6)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        actions = action_array(policy, observation_batch(pool, np.arange(start, stop)))
        normalized = np.abs((np.asarray(actions, dtype=np.float64).reshape(stop - start, -1)
                             - midpoint) / half_width)
        result[start:stop] = np.max(normalized, axis=1)
    return result


def corner_scores(pool: dict[str, np.ndarray], policy: Any, action_space: Any,
                  config: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Score broad, reachable corners using only state and original-policy evidence."""
    keys = sorted(key[6:] for key in pool if key.startswith("part__"))
    requested = config.get("corner_parts", {})
    selected_parts: list[np.ndarray] = []
    for key in keys:
        values = np.asarray(pool[f"part__{key}"], dtype=np.float64)
        dimensions = requested.get(key)
        if dimensions is None:
            dimensions = list(range(values.shape[1]))
        dimensions = np.asarray(dimensions, dtype=np.int64)
        if len(dimensions):
            selected_parts.append(values[:, dimensions])
    corner_flat = np.concatenate(selected_parts, axis=1) if selected_parts else np.asarray(pool["flat"])
    normalized, _ = normalized_features(corner_flat)
    absolute = np.abs(np.asarray(normalized, dtype=np.float64))
    width = max(1, min(int(config.get("corner_top_dimensions", 4)), absolute.shape[1]))
    tail = np.partition(absolute, -width, axis=1)[:, -width:].mean(axis=1)
    progress = trajectory_progress(pool)
    extreme = action_extremity(
        pool, policy, action_space, int(config.get("sensitivity", {}).get("batch_size", 512)))
    weights = config.get("corner_weights", {"state_tail": 0.55, "trajectory_progress": 0.30,
                                             "action_extremity": 0.15})
    score = (
        float(weights.get("state_tail", 0.55)) * percentile_rank(tail)
        + float(weights.get("trajectory_progress", 0.30)) * percentile_rank(progress)
        + float(weights.get("action_extremity", 0.15)) * percentile_rank(extreme)
    )
    return score, {"corner_state_tail": tail, "corner_trajectory_progress": progress,
                   "corner_action_extremity": extreme}


def select(pool: dict[str, np.ndarray], scores: np.ndarray, corners: np.ndarray,
           suite_count: int, per_suite: dict[str, int], rng: np.random.Generator,
           corner_candidate_multiplier: int = 4) -> tuple[np.ndarray, np.ndarray]:
    count = len(pool["flat"])
    totals = {key: suite_count * int(value) for key, value in per_suite.items()}
    available = np.ones(count, dtype=bool)
    random_indices = rng.choice(count, totals.get("random", 0), replace=False)
    available[random_indices] = False
    order = np.argsort(scores, kind="stable")[::-1]
    sensitive = order[available[order]][:totals.get("policy_boundary", 0)]
    available[sensitive] = False

    corner_total = totals.get("corner", 0)
    if corner_total:
        corner_order = np.argsort(corners, kind="stable")[::-1]
        corner_pool_count = min(int(available.sum()), max(corner_total,
                                corner_total * int(corner_candidate_multiplier)))
        corner_pool = corner_order[available[corner_order]][:corner_pool_count]
        corner_features, _ = normalized_features(pool["flat"][corner_pool])
        # Choose diverse states from the high-corner-score pool instead of
        # repeatedly selecting one extreme dimension or one late trajectory.
        corner_indices = corner_pool[greedy_select(corner_features, corner_total)]
        available[corner_indices] = False
    else:
        corner_indices = np.empty(0, dtype=np.int64)

    remaining = np.flatnonzero(available)
    normalized, _ = normalized_features(pool["flat"][remaining])
    diverse = remaining[greedy_select(normalized, totals.get("diversity", 0))]
    indices = np.concatenate([random_indices, sensitive, corner_indices, diverse])
    labels = np.concatenate([
        np.full(len(random_indices), "random", dtype="U20"),
        np.full(len(sensitive), "policy_boundary", dtype="U20"),
        np.full(len(corner_indices), "corner", dtype="U20"),
        np.full(len(diverse), "diversity", dtype="U20"),
    ])
    return indices, labels


def arrange(indices: np.ndarray, labels: np.ndarray, start_suite: int,
            suite_count: int, per_suite: dict[str, int],
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = {key: np.flatnonzero(labels == key) for key in per_suite}
    for positions in groups.values():
        rng.shuffle(positions)
    offsets = {key: 0 for key in groups}
    order, suites = [], []
    # k-of-n decisions are invariant to case order. Put the most likely
    # fault-revealing original-policy cases first so positive decisions can
    # terminate earlier, while preserving exactly the same suite membership.
    priority = [key for key in ("corner", "policy_boundary", "diversity", "random") if key in per_suite]
    priority.extend(key for key in per_suite if key not in priority)
    for suite in range(start_suite, start_suite + suite_count):
        positions = []
        for key in priority:
            amount = per_suite[key]
            lo, hi = offsets[key], offsets[key] + int(amount)
            positions.extend(int(x) for x in groups[key][lo:hi])
            offsets[key] = hi
        order.extend(positions); suites.extend([suite] * len(positions))
    order = np.asarray(order, dtype=np.int64)
    return indices[order], labels[order], np.asarray(suites, dtype=np.int16)


def generate(config_path: Path) -> None:
    config = read_json(config_path)
    root = config_path.parent
    candidate_config = (root / config["candidate_config"]).resolve()
    candidate_root = candidate_config.parent
    candidate_archive = candidate_root / "source_test_cases.npz"
    if not candidate_archive.is_file():
        raise FileNotFoundError(f"Generate the candidate archive first: {candidate_archive}")
    mr_config_path = (root / config["mr_config"]).resolve()
    mr_config = read_json(mr_config_path)
    original_model = (root / config["original_model"]).resolve()
    env_root = mr_config_path.parents[1]
    env = make_environment(mr_config)
    try:
        policy, metadata = load_policy(str(original_model), "sb3", mr_config, env_root, env)
        action_space = env.action_space
    finally:
        env.close()
    rng = np.random.default_rng(int(config["selection_seed"]))
    with np.load(candidate_archive) as reset_data:
        train_pool = candidate_pool(candidate_config, "threshold_train", reset_data, rng)
        eval_pool = candidate_pool(candidate_config, "evaluation", reset_data, rng)
    mutable = {str(k): [int(x) for x in v] for k, v in config["sensitivity_parts"].items()}
    settings = config["sensitivity"]
    train_score = sensitivity_scores(train_pool, policy, action_space, mutable,
                                     int(config["selection_seed"]) + 11,
                                     float(settings["fraction"]), int(settings["repeats"]),
                                     int(settings.get("batch_size", 512)))
    eval_score = sensitivity_scores(eval_pool, policy, action_space, mutable,
                                    int(config["selection_seed"]) + 29,
                                    float(settings["fraction"]), int(settings["repeats"]),
                                    int(settings.get("batch_size", 512)))
    train_corner, train_corner_parts = corner_scores(train_pool, policy, action_space, config)
    eval_corner, eval_corner_parts = corner_scores(eval_pool, policy, action_space, config)
    per_suite = config["per_suite"]
    train_suites_count = int(config.get("threshold_suite_count", 40))
    eval_suites_count = int(config.get("evaluation_suite_count", 10))
    multiplier = int(config.get("corner_candidate_multiplier", 4))
    ti, tl = select(train_pool, train_score, train_corner, train_suites_count,
                    per_suite, rng, multiplier)
    ei, el = select(eval_pool, eval_score, eval_corner, eval_suites_count,
                    per_suite, rng, multiplier)
    ti, tl, ts = arrange(ti, tl, 0, train_suites_count, per_suite, rng)
    ei, el, es = arrange(ei, el, train_suites_count, eval_suites_count, per_suite, rng)
    output = (root / config.get("output", "cases")).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite selected cases: {output}")
    output.mkdir(parents=True)
    part_keys = sorted(key for key in train_pool if key.startswith("part__"))
    combined = {"obs__" + key[6:]: np.concatenate([train_pool[key][ti], eval_pool[key][ei]]) for key in part_keys}
    def metadata_field(name: str) -> np.ndarray:
        return np.concatenate([train_pool[name][ti], eval_pool[name][ei]])
    trajectory_files = metadata_field("trajectory_file").astype("U520")
    for i, value in enumerate(trajectory_files):
        if value:
            trajectory_files[i] = os.path.relpath((candidate_root / value).resolve(), output)
    labels = np.concatenate([tl, el])
    suites = np.concatenate([ts, es])
    combined.update({
        "reset_seed": metadata_field("reset_seed"), "suite_id": suites,
        "split": np.concatenate([np.full(len(ti), "threshold_train", dtype="U16"),
                                 np.full(len(ei), "evaluation", dtype="U16")]),
        "sampling_stratum": labels, "source_type": metadata_field("source_type"),
        "trajectory_file": trajectory_files,
        "trajectory_step": metadata_field("trajectory_step"),
        "policy_sensitivity": np.concatenate([train_score[ti], eval_score[ei]]),
        "corner_score": np.concatenate([train_corner[ti], eval_corner[ei]]),
    })
    for field in train_corner_parts:
        combined[field] = np.concatenate([train_corner_parts[field][ti], eval_corner_parts[field][ei]])
    archive = output / "source_test_cases.npz"
    np.savez_compressed(archive, **combined)
    flat = np.concatenate([combined[key] for key in sorted(combined) if key.startswith("obs__")], axis=1)
    quantiles = np.quantile(flat, [0.0, 0.01, 0.5, 0.99, 1.0], axis=0)
    offset, parts = 0, {}
    for key in sorted(key[5:] for key in combined if key.startswith("obs__")):
        array = combined[f"obs__{key}"]
        size = int(np.prod(array.shape[1:]))
        parts[key] = {"shape": list(array.shape[1:]), "flat_size": size, "flat_slice": [offset, offset + size]}
        offset += size
    manifest = {
        "protocol": "MDPMorph v2 baseline-only policy-sensitive case selection",
        "env_id": mr_config["env_id"], "env_kwargs": mr_config.get("env_kwargs", {}),
        "source_case_definition": "reachable reset and original-agent trajectory states",
        "suite_count": train_suites_count + eval_suites_count, "cases_per_suite": sum(per_suite.values()),
        "total_cases": len(suites),
        "threshold_training": {"suite_ids": [0, train_suites_count - 1], "suite_count": train_suites_count, "case_count": len(ti)},
        "evaluation": {"suite_ids": [train_suites_count, train_suites_count + eval_suites_count - 1], "suite_count": eval_suites_count, "case_count": len(ei)},
        "sampling": {"per_suite": per_suite, "uses_mutant_outputs": False,
                     "policy_sensitivity": settings, "original_policy": metadata,
                     "corner_definition": {
                         "parts": config.get("corner_parts", "all observation parts"),
                         "weights": config.get("corner_weights", {
                             "state_tail": 0.55, "trajectory_progress": 0.30,
                             "action_extremity": 0.15}),
                         "candidate_multiplier": multiplier,
                         "selection": "max-min diversity within the highest-scoring corner pool",
                         "uses_mutants": False,
                     },
                     "description": "Random, original-policy-boundary, reachable corner, and max-min diversity strata."},
        "observation_schema": {"parts": parts, "flat_size": offset},
        "selected_observation_statistics": {name: [float(x) for x in row] for name, row in zip(("minimum", "q01", "median", "q99", "maximum"), quantiles)},
        "files": {"archive": archive.name, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "case_index": "case_index.csv", "suite_manifest": "suite_manifest.json"},
    }
    write_json(output / "manifest.json", manifest)
    suite_manifest = []
    for suite in range(train_suites_count + eval_suites_count):
        mask = suites == suite
        suite_manifest.append({"suite_id": suite, "split": "threshold_train" if suite < train_suites_count else "evaluation", "case_count": int(mask.sum()), "strata": {key: int(np.sum(labels[mask] == key)) for key in per_suite}})
    write_json(output / "suite_manifest.json", suite_manifest)
    with (output / "case_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "suite_id", "split", "sampling_stratum", "source_type",
                         "policy_sensitivity", "corner_score", "corner_state_tail",
                         "corner_trajectory_progress", "corner_action_extremity",
                         "reset_seed", "trajectory_file", "trajectory_step"])
        for i in range(len(suites)):
            writer.writerow([f"case_{i:05d}", int(suites[i]), combined["split"][i], labels[i],
                             combined["source_type"][i], float(combined["policy_sensitivity"][i]),
                             float(combined["corner_score"][i]), float(combined["corner_state_tail"][i]),
                             float(combined["corner_trajectory_progress"][i]),
                             float(combined["corner_action_extremity"][i]),
                             int(combined["reset_seed"][i]), trajectory_files[i],
                             int(combined["trajectory_step"][i])])
    print(json.dumps({"environment": mr_config["name"], "cases": len(suites), "uses_mutants": False, "output": str(output)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Select MR cases using original-policy sensitivity only")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    generate(args.config.resolve())


if __name__ == "__main__":
    main()
