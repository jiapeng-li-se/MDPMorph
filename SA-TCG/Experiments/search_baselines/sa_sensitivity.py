"""Small, paired, one-factor-at-a-time sensitivity study for SA-TCG.

This is deliberately separate from profile selection and the main search runs.
It never changes the frozen profile or any MR threshold.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import re


DEFAULT_RELATIONS = ("MR1.2", "MR3.2")
DEFAULT_OPERATORS = (("DeepMutation", "GF"), ("DeepMutation", "AFR"),
                     ("muPRL", "SDF"), ("muPRL", "NEI"))
LOOPS = (5, 10, 20)
RADII = ((0.50, 0.02), (0.75, 0.03), (1.00, 0.05))
WEIGHTS = (0.15, 0.25, 0.40)


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _resolve(folder: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (folder / path).resolve()


def _variants(base: dict) -> list[dict]:
    """Return baseline plus exactly two alternatives for each factor."""
    variants = [{"name": "baseline", "factor": "baseline", "parameters": dict(base)}]
    for level in LOOPS:
        if level != base["inner_loop"]:
            parameters = dict(base)
            parameters["inner_loop"] = level
            variants.append({"name": f"loop_{level}", "factor": "inner_loop",
                             "parameters": parameters})
    for start, end in RADII:
        if (start, end) != (base["start_radius_fraction"],
                            base["end_radius_fraction"]):
            parameters = dict(base)
            parameters.update(start_radius_fraction=start,
                              end_radius_fraction=end)
            variants.append({"name": f"radius_{start:g}_{end:g}",
                             "factor": "radius_pair", "parameters": parameters})
    for weight in WEIGHTS:
        if weight != base["diversity_weight_initial"]:
            parameters = dict(base)
            parameters["diversity_weight_initial"] = weight
            variants.append({"name": f"diversity_{weight:g}",
                             "factor": "diversity_weight_initial",
                             "parameters": parameters})
    if len(variants) != 7:
        raise ValueError("The frozen baseline must use one of the registered levels "
                         "for every factor; expected seven variants")
    return variants


def make_plan(env_root: Path, relations: tuple[str, ...], runs: int,
              budget: int, per_operator: int, seed_base: int,
              study_name: str = "sa_tcg_sensitivity") -> dict:
    tuned = env_root / "sa_tcg_tuned" / "config.json"
    frozen = json.loads(tuned.read_text(encoding="utf-8"))
    if frozen["environment"] != env_root.name:
        raise ValueError("Frozen profile environment mismatch")
    config_dir = tuned.parent
    paths = {key: _resolve(config_dir, frozen[key])
             for key in ("mr_config", "rules", "source_cases")}
    manifest = env_root / "mr_evaluation" / "output" / "evaluation_inventory.json"
    inventory = json.loads(manifest.read_text(encoding="utf-8"))
    if inventory.get("split") != "evaluation" or inventory.get("total_mutants") != 120:
        raise ValueError("Expected the held-out 120-mutant evaluation inventory")
    selected = []
    for family, operator in DEFAULT_OPERATORS:
        matches = sorted((item for item in inventory["mutants"]
                          if item["family"] == family and item["operator"] == operator),
                         key=lambda item: item["mutant_id"])
        if len(matches) < per_operator:
            raise ValueError(f"Too few {family}/{operator} mutants")
        for item in matches[:per_operator]:
            if file_sha256(Path(item["model"])) != item["sha256"]:
                raise ValueError(f"Model hash mismatch: {item['mutant_id']}")
            selected.append(item)
    jobs = []
    for relation_index, relation in enumerate(relations):
        if relation not in frozen["sa_parameters_by_relation"]:
            raise ValueError(f"No frozen SA parameters for {relation}")
        variants = _variants(frozen["sa_parameters_by_relation"][relation])
        for mutant_index, mutant in enumerate(selected):
            for run_index in range(runs):
                # This seed is identical across all seven variants of a pair.
                seed = seed_base + relation_index * 100000 + mutant_index * 100 + run_index
                for variant in variants:
                    jobs.append({"relation": relation, "mutant_id": mutant["mutant_id"],
                                 "family": mutant["family"], "operator": mutant["operator"],
                                 "model": mutant["model"], "model_sha256": mutant["sha256"],
                                 "policy_kind": mutant["policy_kind"], "seed": seed,
                                 **variant})
    path_metadata = {key: {"path": str(path), "sha256": file_sha256(path)}
                     for key, path in paths.items()}
    return {"schema": 1, "environment": env_root.name,
            "protocol": "paired OFAT, frozen SA profile, held-out evaluation mutants",
            "budget_candidate_pairs": budget, "runs_per_mutant": runs,
            "mutants_per_operator": per_operator, "relations": list(relations),
            "operators": [list(item) for item in DEFAULT_OPERATORS],
            "seed_base": seed_base, "inputs": path_metadata,
            "inventory": {"path": str(manifest), "sha256": file_sha256(manifest)},
            "job_count": len(jobs), "jobs": jobs}


def ensure_plan(env_root: Path, relations: tuple[str, ...], runs: int,
                budget: int, per_operator: int, seed_base: int,
                study_name: str = "sa_tcg_sensitivity") -> tuple[Path, dict]:
    if not re.fullmatch(r"sa_tcg_sensitivity(?:_[a-z0-9_]+)?", study_name):
        raise ValueError("Invalid sensitivity study name")
    folder = env_root / study_name
    folder.mkdir(exist_ok=True)
    path = folder / "plan.json"
    proposed = make_plan(env_root, relations, runs, budget, per_operator,
                         seed_base, study_name)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if digest(existing) != digest(proposed):
            raise ValueError("Existing sensitivity plan differs. Keep that run intact; "
                             "use a different output directory or finish it first.")
        return folder, existing
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(proposed, indent=2), encoding="utf-8")
    temporary.replace(path)
    return folder, proposed


def result_path(folder: Path, job: dict) -> Path:
    return (folder / "results" / job["relation"] / job["mutant_id"]
            / f"seed_{job['seed']}" / job["name"] / "result.json")


def valid_result(path: Path, job: dict, plan: dict) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        marker = payload["sensitivity_job"]
        return (marker["signature"] == digest(job)
                and marker["plan_signature"] == digest(plan)
                and payload["budget_candidate_pairs"] == plan["budget_candidate_pairs"]
                and payload["model"]["sha256"] == job["model_sha256"]
                and payload["relation"] == job["relation"]
                and payload["seed"] == job["seed"])
    except (KeyError, ValueError, TypeError, OSError):
        return False


def run_jobs(folder: Path, plan: dict, max_jobs: int) -> None:
    from .sa_runner import run

    done = 0
    for index, job in enumerate(plan["jobs"], 1):
        destination = result_path(folder, job)
        if valid_result(destination, job, plan):
            continue
        if destination.parent.exists():
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            preserved = destination.parent.with_name(
                destination.parent.name + f".incomplete_{stamp}")
            shutil.move(str(destination.parent), str(preserved))
            print(f"Preserved incomplete output at {preserved}", flush=True)
        if max_jobs and done >= max_jobs:
            break
        p = job["parameters"]
        source = plan["inputs"]
        print(f"[{index}/{plan['job_count']}] {job['relation']} {job['mutant_id']} "
              f"seed={job['seed']} {job['name']}", flush=True)
        try:
            payload = run(Path(source["mr_config"]["path"]),
                          Path(source["rules"]["path"]), Path(job["model"]),
                          job["policy_kind"], job["relation"], job["seed"],
                          plan["budget_candidate_pairs"], destination.parent,
                          "evaluation", Path(source["source_cases"]["path"]),
                          p["initial_temperature"], p["minimum_temperature"],
                          p["inner_loop"], p.get("cooling_rate"),
                          p["neighbor_sample_size"], p["start_radius_fraction"],
                          p["end_radius_fraction"], p["global_jump_probability"],
                          p["diversity_steps"], p["avoid_revisits"],
                          p["diversity_weight_initial"], p["diversity_weight_final"])
            payload["sensitivity_job"] = {"signature": digest(job),
                                          "plan_signature": digest(plan),
                                          "factor": job["factor"],
                                          "variant": job["name"]}
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(destination)
            done += 1
        except Exception:
            # The original result and traceback remain available for inspection.
            raise
    print(f"Completed {done} new search jobs; resume skips matching results.")


def summarize(folder: Path, plan: dict) -> None:
    rows = []
    missing = []
    for job in plan["jobs"]:
        path = result_path(folder, job)
        if not valid_result(path, job, plan):
            missing.append(str(path))
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        found = bool(result["found"])
        budget = plan["budget_candidate_pairs"]
        rows.append({"environment": plan["environment"], "relation": job["relation"],
                     "mutant_id": job["mutant_id"], "family": job["family"],
                     "operator": job["operator"], "seed": job["seed"],
                     "factor": job["factor"], "variant": job["name"],
                     "found": int(found), "IFF": result["IFF_candidate_pairs"],
                     "penalized_IFF": result["IFF_candidate_pairs"] if found else budget,
                     "TFF_seconds": result["TFF_seconds"],
                     "process_cpu_seconds": result["resource_usage"].get(
                         "process_cpu_seconds")})
    out = folder / "summary"
    out.mkdir(exist_ok=True)
    if rows:
        with (out / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    groups = sorted({(r["relation"], r["variant"], r["factor"]) for r in rows})
    aggregate = []
    for relation, variant, factor in groups:
        subset = [r for r in rows if (r["relation"], r["variant"], r["factor"])
                  == (relation, variant, factor)]
        successes = [r for r in subset if r["found"]]
        cpu = [r["process_cpu_seconds"] for r in subset
               if r["process_cpu_seconds"] is not None]
        aggregate.append({"relation": relation, "variant": variant,
                          "factor": factor, "runs": len(subset),
                          "successes": len(successes),
                          "success_rate": len(successes) / len(subset),
                          "penalized_IFF_mean": statistics.mean(
                              r["penalized_IFF"] for r in subset),
                          "TFF_mean_successes": (statistics.mean(
                              r["TFF_seconds"] for r in successes)
                              if successes else None),
                          "CPU_seconds_mean": statistics.mean(cpu) if cpu else None})
    if aggregate:
        with (out / "variants.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
            writer.writeheader()
            writer.writerows(aggregate)
    status = {"completed": len(rows), "planned": plan["job_count"],
              "missing": len(missing), "complete": not missing,
              "warning": ("Partial results: do not compare variants until every "
                          "planned job is complete" if missing else None)}
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("plan", "run", "summarize"), required=True)
    parser.add_argument("--relations", default=",".join(DEFAULT_RELATIONS))
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--per-operator", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=970000)
    parser.add_argument("--study-name", default="sa_tcg_sensitivity")
    parser.add_argument("--max-jobs", type=int, default=0,
                        help="Run at most this many new jobs; zero means all")
    args = parser.parse_args()
    if min(args.runs, args.budget, args.per_operator) < 1 or args.max_jobs < 0:
        parser.error("runs, budget, per-operator must be positive; max-jobs >= 0")
    if args.per_operator > 10:
        parser.error("per-operator must not exceed 10")
    relations = tuple(s.strip().upper() for s in args.relations.split(",") if s.strip())
    if not relations or len(relations) != len(set(relations)):
        parser.error("relations must be a nonempty, unique comma-separated list")
    folder, plan = ensure_plan(args.environment_root.resolve(), relations,
                               args.runs, args.budget, args.per_operator,
                               args.seed_base, args.study_name)
    if args.stage == "plan":
        print(json.dumps({"environment": plan["environment"],
                          "relations": plan["relations"],
                          "mutants": len(DEFAULT_OPERATORS) * args.per_operator,
                          "runs_per_mutant": args.runs, "variants": 7,
                          "jobs": plan["job_count"], "budget": args.budget,
                          "plan": str(folder / "plan.json")}, indent=2))
    elif args.stage == "run":
        run_jobs(folder, plan, args.max_jobs)
    else:
        summarize(folder, plan)


if __name__ == "__main__":
    main()
