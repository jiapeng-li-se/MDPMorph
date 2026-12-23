"""RQ5 ablation diagnostics using paired tasks and stored SA histories.

Reads existing result.json files only; it never launches a search. Writes
compact CSV/JSON summaries under Experiments/rq5_ablation_results.
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from setup_rq5_ablation import ENVIRONMENTS


ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2",
             "MR3.3", "MR4", "MR5")
RUN_RE = re.compile(r"^run_01_seed\d+$")
BUDGET_POINTS = (100, 200, 500, 1000)


def source(env_root: Path, method: str, relation: str) -> Path:
    if relation in {"MR4", "MR5"}:
        name = "sa_tcg_rq5_mr45" if method == "SA-TCG" else "sa_star_rq5_mr45"
        return env_root / name / "output" / "data"
    if method == "SA-TCG" and env_root.name != "BipedalWalker":
        return (env_root / "sa_tcg_budget1000_once_all120" /
                "output_budget1000_once_all120" / "data")
    name = "sa_tcg_rq5_mr1to3" if method == "SA-TCG" else "sa_star_rq5_mr1to3"
    return env_root / name / "output" / "data"


def archive_lookup(env: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    with np.load(ROOT / env / "mr_v2" / "candidate_cases" /
                 "source_test_cases.npz", allow_pickle=False) as archive:
        mask = archive["split"] == "evaluation"
        suite = np.asarray(archive["suite_id"][mask], dtype=int)
        parts = sorted(k[5:] for k in archive.files if k.startswith("obs__"))
        features = np.concatenate([
            np.asarray(archive[f"obs__{part}"][mask], dtype=float).reshape(mask.sum(), -1)
            for part in parts
        ], axis=1)
    suite_count = len(set(suite.tolist()))
    # Fixed, environment-specific deciles capture marginal state-space coverage.
    bounds = np.quantile(features, np.linspace(0.1, 0.9, 9), axis=0)
    return suite, features, bounds, suite_count


def load_one(path: Path, method: str, relation: str,
             suite_by_candidate: np.ndarray,
             features_by_candidate: np.ndarray,
             decile_bounds: np.ndarray,
             suite_count: int) -> dict:
    p = json.loads(path.read_text(encoding="utf-8"))
    if p.get("method") != method or p.get("relation") != relation:
        raise ValueError(f"Wrong method/relation in {path}")
    if int(p.get("budget_candidate_pairs", -1)) != 1000:
        raise ValueError(f"Unexpected budget in {path}")
    if not isinstance(p.get("history"), list) or not p["history"]:
        raise ValueError(f"Missing candidate history in {path}")
    history = p["history"]
    candidate_ids = [int(x["candidate_index"]) for x in history]
    if any(i < 0 or i >= len(suite_by_candidate) for i in candidate_ids):
        raise ValueError(f"Candidate index outside evaluation archive: {path}")
    visited_suites = len(set(int(suite_by_candidate[i]) for i in candidate_ids))
    selected = features_by_candidate[sorted(set(candidate_ids))]
    state_coverage = mean(
        len(set(np.searchsorted(decile_bounds[:, d], selected[:, d], side="right").tolist())) / 10.0
        for d in range(selected.shape[1]))
    # SA-TCG records the negative trajectory-distance term. Negating it gives
    # the nonnegative normalized trajectory-diversity contribution.
    div = [-float(x.get("diversity", 0.0)) for x in history]
    res = p.get("resource_usage", {})
    cpu = res.get("process_cpu_seconds")
    if cpu is None:
        raise ValueError(f"Missing process CPU time in {path}")
    found = bool(p["found"])
    iff = int(p["IFF_candidate_pairs"]) if found else None
    return {
        "path": str(path), "mutant": path.parents[2].name,
        "seed": int(p["seed"]), "found": found, "iff": iff,
        "tff": float(p["TFF_seconds"]) if found else None,
        "cpu": float(cpu), "evaluations": len(history),
        "unique_candidates": len(set(candidate_ids)),
        "unique_candidate_fraction": len(set(candidate_ids)) / len(history),
        "unique_suites_visited": visited_suites,
        "suite_coverage_fraction": visited_suites / suite_count if suite_count else None,
        "state_marginal_decile_coverage": state_coverage,
        "diversity_values": div,
        "hashes": (p.get("model", {}).get("sha256"),
                   p.get("source_cases_sha256"), p.get("rules_sha256")),
    }


def load_cell(env: str, relation: str,
              suite_by_candidate: np.ndarray, features_by_candidate: np.ndarray,
              decile_bounds: np.ndarray, suite_count: int
              ) -> tuple[dict[str, dict], dict[str, dict]]:
    out = {}
    for method in ("SA-TCG", "SA-TCG*"):
        rows = {}
        base = source(ROOT / env, method, relation)
        for path in base.glob(f"*/{relation}/run_01_seed*/result.json"):
            if not RUN_RE.fullmatch(path.parent.name):
                continue
            row = load_one(path, method, relation, suite_by_candidate,
                           features_by_candidate, decile_bounds,
                           max(1, suite_count))
            rows[row["mutant"]] = row
        out[method] = rows
    a, b = out["SA-TCG"], out["SA-TCG*"]
    common = sorted(set(a) & set(b))
    # Only compare complete, exactly paired cells. Input/model hashes and seeds
    # are expected to match for the ablation.
    for mutant in common:
        if a[mutant]["seed"] != b[mutant]["seed"]:
            raise ValueError(f"Seed mismatch: {env}/{relation}/{mutant}")
        if a[mutant]["hashes"] != b[mutant]["hashes"]:
            raise ValueError(f"Model/input hash mismatch: {env}/{relation}/{mutant}")
    if len(common) != 120 or len(a) != 120 or len(b) != 120:
        return {}, {}
    return ({k: a[k] for k in common}, {k: b[k] for k in common})


def avg(values):
    return mean(values) if values else None


def method_stats(rows: list[dict]) -> dict:
    successful = [r for r in rows if r["found"]]
    netp = len(successful)
    return {
        "runs": len(rows), "NETP": netp,
        "success_rate": netp / len(rows) if rows else None,
        "TFF_success_only_s": avg([r["tff"] for r in successful]),
        "IFF_success_only": avg([r["iff"] for r in successful]),
        "IFF_penalized_all_1000": avg([r["iff"] if r["found"] else 1000
                                       for r in rows]),
        "CPU_s_per_search_all": avg([r["cpu"] for r in rows]),
        "CPU_s_per_effective_pair": sum(r["cpu"] for r in rows) / netp
        if netp else None,
        "unique_candidates_per_search": avg([r["unique_candidates"] for r in rows]),
        "unique_candidate_fraction": avg([r["unique_candidate_fraction"] for r in rows]),
        "unique_suites_per_search": avg([r["unique_suites_visited"] for r in rows]),
        "suite_coverage_fraction": avg([r["suite_coverage_fraction"] for r in rows]),
        "state_marginal_decile_coverage": avg(
            [r["state_marginal_decile_coverage"] for r in rows]),
        "mean_logged_trajectory_diversity": avg(
            [v for r in rows for v in r["diversity_values"]]),
    }


def bootstrap_cell_ci(values: list[float], seed: int = 7281,
                      reps: int = 10000) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    rng = random.Random(seed)
    n = len(values)
    draws = sorted(mean(values[rng.randrange(n)] for _ in range(n))
                   for _ in range(reps))
    return draws[int(0.025 * reps)], draws[min(reps - 1, int(0.975 * reps))]


def main() -> None:
    cells = []
    all_rows = {"SA-TCG": [], "SA-TCG*": []}
    paired_task_rows = []
    for env in ENVIRONMENTS:
        suite_by_candidate, features_by_candidate, decile_bounds, suite_count = archive_lookup(env)
        for relation in RELATIONS:
            a, b = load_cell(env, relation, suite_by_candidate,
                             features_by_candidate, decile_bounds, suite_count)
            if not a:
                cells.append({"environment": env, "relation": relation,
                              "paired_mutants": 0, "status": "incomplete"})
                continue
            ar, br = list(a.values()), list(b.values())
            all_rows["SA-TCG"].extend(ar)
            all_rows["SA-TCG*"].extend(br)
            cell = {"environment": env, "relation": relation,
                    "paired_mutants": len(ar), "status": "complete"}
            for method, rows in (("SA", ar), ("SA_star", br)):
                for key, value in method_stats(rows).items():
                    cell[f"{method}_{key}"] = value
            common_success = [(a[k], b[k]) for k in sorted(a)
                              if a[k]["found"] and b[k]["found"]]
            cell["both_success_pairs"] = len(common_success)
            cell["paired_TFF_delta_SA_minus_star_s"] = avg(
                [x["tff"] - y["tff"] for x, y in common_success])
            cell["paired_IFF_delta_SA_minus_star"] = avg(
                [x["iff"] - y["iff"] for x, y in common_success])
            cell["NETP_delta_SA_minus_star"] = sum(x["found"] for x in ar) - sum(
                y["found"] for y in br)
            cell["paired_IFF_wins_SA"] = sum(
                (x["found"] and not y["found"]) or
                (x["found"] and y["found"] and x["iff"] < y["iff"])
                for x, y in zip(ar, br))
            cell["paired_IFF_ties"] = sum(
                (x["found"] == y["found"] and
                 (not x["found"] or x["iff"] == y["iff"]))
                for x, y in zip(ar, br))
            cell["paired_IFF_losses_SA"] = 120 - cell["paired_IFF_wins_SA"] - cell["paired_IFF_ties"]
            cells.append(cell)
            for x, y in common_success:
                paired_task_rows.append({
                    "environment": env, "relation": relation,
                    "SA_TFF_s": x["tff"], "SA_star_TFF_s": y["tff"],
                    "SA_IFF": x["iff"], "SA_star_IFF": y["iff"],
                    "delta_TFF_SA_minus_star_s": x["tff"] - y["tff"],
                    "delta_IFF_SA_minus_star": x["iff"] - y["iff"],
                })

    complete = [c for c in cells if c["status"] == "complete"]
    summary = {m: method_stats(r) for m, r in all_rows.items()}
    # Paired task differences are first averaged within each complete env-MR
    # cell, then cells receive equal weight (macro average, as in RQ4).
    paired_rows = []
    for metric, field in (("TFF", "paired_TFF_delta_SA_minus_star_s"),
                          ("IFF", "paired_IFF_delta_SA_minus_star")):
        vals = [float(c[field]) for c in complete if c.get(field) is not None]
        lo, hi = bootstrap_cell_ci(vals)
        paired_rows.append({"metric": metric, "cells_with_both_successes": len(vals),
                            "macro_mean_delta_SA_minus_star": avg(vals),
                            "bootstrap_95pct_CI_low": lo,
                            "bootstrap_95pct_CI_high": hi})
    cpu_deltas = [float(c["SA_CPU_s_per_search_all"] -
                        c["SA_star_CPU_s_per_search_all"])
                  for c in complete]
    lo, hi = bootstrap_cell_ci(cpu_deltas)
    paired_rows.append({"metric": "CPU_seconds_per_search_all",
                        "cells_with_both_successes": len(cpu_deltas),
                        "macro_mean_delta_SA_minus_star": avg(cpu_deltas),
                        "bootstrap_95pct_CI_low": lo,
                        "bootstrap_95pct_CI_high": hi})
    for metric, field in (
        ("evaluation_suite_coverage_fraction",
         "suite_coverage_fraction"),
        ("initial_state_marginal_decile_coverage",
         "state_marginal_decile_coverage"),
        ("logged_trajectory_diversity", "mean_logged_trajectory_diversity"),
    ):
        vals = [float(c[f"SA_{field}"] - c[f"SA_star_{field}"])
                for c in complete]
        lo, hi = bootstrap_cell_ci(vals)
        paired_rows.append({"metric": metric,
                            "cells_with_both_successes": len(vals),
                            "macro_mean_delta_SA_minus_star": avg(vals),
                            "bootstrap_95pct_CI_low": lo,
                            "bootstrap_95pct_CI_high": hi})
    netp_deltas = [float(c["NETP_delta_SA_minus_star"]) / 120 for c in complete]
    lo, hi = bootstrap_cell_ci(netp_deltas)
    paired_rows.append({"metric": "NETP_rate_difference", "cells_with_both_successes": len(netp_deltas),
                        "macro_mean_delta_SA_minus_star": avg(netp_deltas),
                        "bootstrap_95pct_CI_low": lo,
                        "bootstrap_95pct_CI_high": hi})

    budget = []
    for cutoff in BUDGET_POINTS:
        for method, rows in all_rows.items():
            effective = sum(r["found"] and r["iff"] <= cutoff for r in rows)
            budget.append({"budget": cutoff, "method": method,
                           "NETP_by_budget": effective,
                           "paired_task_denominator": len(rows),
                           "NETP_rate_by_budget": effective / len(rows) if rows else None})

    out = ROOT / "rq5_ablation_results" / f"mechanism_analysis_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("by_environment_mr.csv", cells),
                       ("paired_inference.csv", paired_rows),
                       ("netp_by_budget.csv", budget),
                       ("paired_success_task_deltas.csv", paired_task_rows)):
        if rows:
            with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
    payload = {"complete_environment_mr_cells": len(complete),
               "expected_environment_mr_cells": len(cells),
               "paired_searches_per_method": len(all_rows["SA-TCG"]),
               "method_summary": summary,
               "paired_macro_inference": paired_rows,
               "budget_points": list(BUDGET_POINTS),
               "notes": [
                   "Exploration breadth is measured as the fraction of distinct evaluation-suite IDs visited per search; it is a coarse archive-coverage proxy, not full continuous-state-space coverage.",
                   "The logged trajectory-diversity term is the algorithm's normalized distance term between the current and reference source trajectories.",
                   "TFF/IFF paired comparisons include only tasks where both methods found a violation.",
                   "CPU seconds per search include all complete paired searches; CPU per effective pair divides total CPU by NETP.",
                   "Bootstrap intervals resample complete environment-MR cells, not individual mutants."
               ], "output_dir": str(out)}
    (out / "overall.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
