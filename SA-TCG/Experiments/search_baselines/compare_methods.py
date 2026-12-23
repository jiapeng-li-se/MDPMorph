"""Compare Random, SimpleGA, and SA-TCG under an identical evaluation budget."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _read_results(root: Path, method: str, budget: int) -> list[dict[str, Any]]:
    rows = []
    for path in root.glob("data/*/*/run_*/result.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        declared = int(payload.get("budget_candidate_pairs",
                                   payload.get("parameters", {}).get(
                                       "evaluation_budget", budget)))
        if declared != budget:
            raise ValueError(f"{path} declares budget {declared}, expected {budget}")
        mutant, relation, run = path.parents[2].name, path.parents[1].name, path.parent.name
        rows.append({
            "method": method, "mutant_id": mutant, "relation": relation,
            "run": run.split("_seed", 1)[0],
            "seed": int(payload["seed"]), "found": int(payload["found"]),
            "IFF": (int(payload["IFF_candidate_pairs"])
                    if payload.get("IFF_candidate_pairs") is not None else budget),
            "TFF": payload.get("TFF_seconds"),
            "executed": int(payload.get("executed_candidate_pairs",
                                        payload.get("evaluations", 0))),
            "elapsed": payload.get("elapsed_seconds"),
            "cpu_seconds": payload.get("resource_usage", {}).get(
                "process_cpu_seconds"),
            "peak_rss_mib": payload.get("resource_usage", {}).get(
                "peak_rss_mib"),
        })
    return rows


def compare(roots: dict[str, Path], budget: int, output: Path) -> None:
    rows = []
    for method, root in roots.items():
        rows.extend(_read_results(root, method, budget))
    if not rows:
        raise FileNotFoundError("No completed result.json files were found")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    summaries = []
    for method in roots:
        selected = [row for row in rows if row["method"] == method]
        if not selected:
            continue
        successful = [row for row in selected if row["found"]]
        success_budget_auc = float(np.mean([
            (budget - row["IFF"] + 1) / budget if row["found"] else 0.0
            for row in selected
        ]))
        def optional_mean(key: str):
            values = [float(row[key]) for row in selected
                      if row.get(key) is not None]
            return float(np.mean(values)) if values else None
        summaries.append({
            "method": method, "runs": len(selected),
            "successes_NETP": len(successful),
            "success_rate": len(successful) / len(selected),
            "IFF_penalized_mean": float(np.mean([row["IFF"] for row in selected])),
            "IFF_penalized_median": float(np.median([row["IFF"] for row in selected])),
            "success_budget_AUC": success_budget_auc,
            "TFF_mean_successes": (float(np.mean([row["TFF"] for row in successful]))
                                   if successful else None),
            "elapsed_seconds_mean_all": optional_mean("elapsed"),
            "process_cpu_seconds_mean_all": optional_mean("cpu_seconds"),
            "peak_rss_mib_mean_all": optional_mean("peak_rss_mib"),
        })

    # Pair by mutant/MR/run number. Seeds may differ by algorithm but the run
    # number denotes the pre-registered paired replicate.
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[(row["mutant_id"], row["relation"], row["run"])][row["method"]] = row
    paired = []
    for baseline in ("Random", "SimpleGA"):
        pairs = [(values["SA-TCG"], values[baseline]) for values in grouped.values()
                 if "SA-TCG" in values and baseline in values]
        if not pairs:
            continue
        wins = sum((left["found"] > right["found"])
                   or (left["found"] == right["found"] == 1
                       and left["IFF"] < right["IFF"]) for left, right in pairs)
        losses = sum((left["found"] < right["found"])
                     or (left["found"] == right["found"] == 1
                         and left["IFF"] > right["IFF"]) for left, right in pairs)
        ties = len(pairs) - wins - losses
        paired.append({"comparison": f"SA-TCG vs {baseline}",
                       "paired_runs": len(pairs), "wins": wins,
                       "ties": ties, "losses": losses,
                       "win_rate_excluding_ties": (
                           wins / (wins + losses) if wins + losses else None)})
    summary_by_method = {item["method"]: item for item in summaries}
    improvements = []
    if "SA-TCG" in summary_by_method:
        sa = summary_by_method["SA-TCG"]
        for baseline in ("Random", "SimpleGA"):
            if baseline not in summary_by_method:
                continue
            other = summary_by_method[baseline]
            success_relative = (
                (sa["success_rate"] - other["success_rate"])
                / other["success_rate"] if other["success_rate"] else None)
            iff_reduction = (
                (other["IFF_penalized_mean"] - sa["IFF_penalized_mean"])
                / other["IFF_penalized_mean"]
                if other["IFF_penalized_mean"] else None)
            improvements.append({
                "comparison": f"SA-TCG vs {baseline}",
                "success_rate_percentage_point_difference": 100.0 * (
                    sa["success_rate"] - other["success_rate"]),
                "success_rate_relative_improvement": success_relative,
                "penalized_IFF_relative_reduction": iff_reduction,
                "success_budget_AUC_difference": (
                    sa["success_budget_AUC"] - other["success_budget_AUC"]),
                "exploratory_target_20pct_success_met": (
                    success_relative is not None and success_relative >= 0.20),
                "exploratory_target_30pct_IFF_met": (
                    iff_reduction is not None and iff_reduction >= 0.30),
            })
    payload = {"candidate_budget": budget, "summary": summaries,
               "paired_comparison": paired,
               "observed_improvements": improvements,
               "claim_rule": (
                   "Claim superiority only if SA-TCG has a higher success rate "
                   "and lower penalized IFF; also report TFF and resource costs.")}
    (output / "comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random", type=Path, required=True)
    parser.add_argument("--simple-ga", type=Path, required=True)
    parser.add_argument("--sa-tcg", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare({"Random": args.random.resolve(),
             "SimpleGA": args.simple_ga.resolve(),
             "SA-TCG": args.sa_tcg.resolve()}, args.budget,
            args.output.resolve())


if __name__ == "__main__":
    main()
