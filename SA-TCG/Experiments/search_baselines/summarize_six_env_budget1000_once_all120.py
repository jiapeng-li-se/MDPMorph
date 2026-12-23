"""Create a new six-environment summary without modifying search results."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from mdpmorph_mrs.core import RELATION_IDS
from mdpmorph_mrs.runner import read_json

from .batch_pipeline import build_search_inventory, select_mutants
from .validate_budget1000_resume import audit


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = (
    "FetchReachDense", "CartPole", "LunarLander", "HalfCheetah",
    "Highway-Parking", "BipedalWalker",
)
METHODS = {
    "SA-TCG": "sa_tcg_budget1000_once_all120",
    "Random": "global_random_budget1000_once_all120",
    "SimpleGA": "simple_ga_budget1000_once_all120",
}
EXPECTED_MUTANTS_PER_ENV_MR = 120
BUDGET = 1000


def _result_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment in ENVIRONMENTS:
        for method, directory in METHODS.items():
            config_path = ROOT / environment / directory / "config.json"
            status = audit(config_path)
            if status["active_output_lock"]:
                raise RuntimeError(
                    f"Search is still active: {environment}/{method}. "
                    "Wait for its output lock to be released before summarizing."
                )
            if (status["complete"] != status["expected"]
                    or status["missing"] or status["invalid_or_incomplete"]):
                raise RuntimeError(
                    f"Incomplete results for {environment}/{method}: "
                    f"{status['complete']}/{status['expected']} complete, "
                    f"{status['missing']} missing, "
                    f"{status['invalid_or_incomplete']} invalid/incomplete. "
                    "Run the resume stage and audit again."
                )

            config = read_json(config_path)
            mutants = select_mutants(
                config, build_search_inventory(config, config_path)
            )
            if len(mutants) != EXPECTED_MUTANTS_PER_ENV_MR:
                raise RuntimeError(
                    f"Expected 120 evaluation mutants in {environment}/{method}; "
                    f"found {len(mutants)}."
                )
            output_root = (config_path.parent /
                           config.get("output_root", "output_budget1000_once_all120"))
            seed_base = int(config.get("seed_base", 930000))
            run_count = int(config.get("independent_runs", 1))
            if run_count != 1:
                raise RuntimeError(
                    f"Expected one run per mutant/MR in {environment}/{method}; "
                    f"config declares {run_count}."
                )

            for mutant_index, mutant in enumerate(mutants):
                for relation_index, relation in enumerate(RELATION_IDS):
                    seed = seed_base + relation_index * 10000 + mutant_index * 100
                    run_id = f"run_01_seed{seed}"
                    path = (output_root / "data" / mutant["mutant_id"] /
                            relation / run_id / "result.json")
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    if payload.get("seed") != seed or payload.get("relation") != relation:
                        raise RuntimeError(f"Unexpected result identity in {path}")
                    found = payload.get("found")
                    if not isinstance(found, bool):
                        raise RuntimeError(f"Missing boolean found field in {path}")
                    iff = payload.get("IFF_candidate_pairs")
                    tff = payload.get("TFF_seconds")
                    resource = payload.get("resource_usage") or {}
                    cpu = resource.get("process_cpu_seconds")
                    if found and (iff is None or tff is None):
                        raise RuntimeError(f"Successful result lacks IFF/TFF: {path}")
                    if found and cpu is None:
                        raise RuntimeError(f"Successful result lacks process CPU time: {path}")
                    rows.append({
                        "environment": environment,
                        "method": method,
                        "mutant_id": mutant["mutant_id"],
                        "relation": relation,
                        "seed": seed,
                        "found": found,
                        "IFF": int(iff) if iff is not None else None,
                        "TFF_seconds": float(tff) if tff is not None else None,
                        "process_cpu_seconds": float(cpu) if cpu is not None else None,
                        "budget": BUDGET,
                    })
    return rows


def _summarize(rows: list[dict[str, Any]], group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(str(row[field]) for field in group_fields)
        groups.setdefault(key, []).append(row)
    output = []
    for key, selected in sorted(groups.items()):
        successes = [row for row in selected if row["found"]]
        penalized_iff = [row["IFF"] if row["found"] else BUDGET for row in selected]
        result = {field: value for field, value in zip(group_fields, key)}
        result.update({
            "runs": len(selected),
            "successes": len(successes),
            "success_rate": len(successes) / len(selected),
            "IFF_mean_successes": mean(row["IFF"] for row in successes) if successes else None,
            "TFF_seconds_mean_successes": mean(row["TFF_seconds"] for row in successes) if successes else None,
            "process_cpu_seconds_mean_successes": mean(row["process_cpu_seconds"] for row in successes) if successes else None,
            "IFF_penalized_mean_all_runs": mean(penalized_iff),
        })
        output.append(result)
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write to {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _comparisons(mr_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["relation"], row["method"]): row for row in mr_rows}
    output = []
    for relation in RELATION_IDS:
        sa = by_key[(relation, "SA-TCG")]
        for baseline in ("Random", "SimpleGA"):
            other = by_key[(relation, baseline)]

            def reduction(metric: str) -> float | None:
                left, right = sa[metric], other[metric]
                if left is None or right in (None, 0):
                    return None
                return 100.0 * (right - left) / right

            output.append({
                "relation": relation,
                "baseline": baseline,
                "SA_success_rate": sa["success_rate"],
                "baseline_success_rate": other["success_rate"],
                "success_rate_difference_pp": 100.0 * (
                    sa["success_rate"] - other["success_rate"]),
                "SA_IFF_mean_successes": sa["IFF_mean_successes"],
                "baseline_IFF_mean_successes": other["IFF_mean_successes"],
                "IFF_reduction_successes_percent": reduction("IFF_mean_successes"),
                "SA_TFF_seconds_mean_successes": sa["TFF_seconds_mean_successes"],
                "baseline_TFF_seconds_mean_successes": other["TFF_seconds_mean_successes"],
                "TFF_reduction_successes_percent": reduction("TFF_seconds_mean_successes"),
                "SA_IFF_penalized_mean": sa["IFF_penalized_mean_all_runs"],
                "baseline_IFF_penalized_mean": other["IFF_penalized_mean_all_runs"],
                "IFF_penalized_reduction_percent": reduction("IFF_penalized_mean_all_runs"),
            })
    return output


def main() -> None:
    rows = _result_rows()
    expected_total = len(ENVIRONMENTS) * len(METHODS) * EXPECTED_MUTANTS_PER_ENV_MR * len(RELATION_IDS)
    if len(rows) != expected_total:
        raise RuntimeError(f"Expected {expected_total} task records; collected {len(rows)}")

    per_environment = _summarize(rows, ("environment", "relation", "method"))
    per_mr = _summarize(rows, ("relation", "method"))
    comparisons = _comparisons(per_mr)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = ROOT / f"search_six_env_720_summary_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "per_environment.csv", per_environment)
    _write_csv(output / "per_mr_all_six_env.csv", per_mr)
    _write_csv(output / "sa_tcg_vs_baselines.csv", comparisons)
    metadata = {
        "protocol": "budget1000_once_all120",
        "environments": list(ENVIRONMENTS),
        "methods": list(METHODS),
        "relations": list(RELATION_IDS),
        "mutants_per_environment_relation": EXPECTED_MUTANTS_PER_ENV_MR,
        "runs_per_mutant_relation": 1,
        "expected_records": expected_total,
        "iff_tff_cpu_success_only": True,
        "failed_run_iff_penalty": BUDGET,
        "mr4_mr5_scope": "main budget1000_once_all120 profile; repeatability-profile reruns are kept separate",
        "source_results_modified": False,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"WROTE {output}")
    print(f"Records: {len(rows)}; six environments × 120 mutants × 9 MRs × 3 methods")


if __name__ == "__main__":
    main()
