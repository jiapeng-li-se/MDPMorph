"""Compare RQ5 SA-TCG* with the validated RQ4 SA-TCG runs.

The comparison pairs identical environment/MR/mutant/run seeds and verifies
the MR, rule, and source-case hashes. It reads existing records only.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
RQ4_CSV = ROOT / "RQ4_result" / "rq4_run_level_records.csv"
ENVS = ("CartPole", "LunarLander", "BipedalWalker", "Highway-Parking",
        "HalfCheetah", "FetchReachDense")
MRS = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2",
       "MR3.3", "MR4", "MR5")
RUN_RE = re.compile(r"^run_01_seed\d+$")


def star_base(env: str, mr: str) -> Path:
    folder = "sa_star_rq5_mr45" if mr in {"MR4", "MR5"} else "sa_star_rq5_mr1to3"
    return ROOT / env / folder / "output" / "data"


def to_bool(value) -> bool:
    if value is True or str(value).lower() == "true":
        return True
    try:
        return float(value) == 1.0
    except (TypeError, ValueError):
        return False


def read_star(path: Path) -> dict:
    p = json.loads(path.read_text(encoding="utf-8"))
    if p.get("method") != "SA-TCG*":
        raise ValueError(f"Wrong method at {path}")
    resource = p.get("resource_usage", {})
    if resource.get("process_cpu_seconds") is None:
        raise ValueError(f"Missing process CPU time at {path}")
    found = bool(p.get("found"))
    return {
        "found": found,
        "netp": int(p.get("NETP_contribution", found)),
        "tff": float(p["TFF_seconds"]) if found and p.get("TFF_seconds") is not None else None,
        "iff": int(p["IFF_candidate_pairs"]) if found and p.get("IFF_candidate_pairs") is not None else None,
        "cpu": float(resource["process_cpu_seconds"]),
        "seed": int(p["seed"]),
        "budget": int(p["budget_candidate_pairs"]),
        "hashes": (p.get("mr_config_sha256"), p.get("rules_sha256"),
                   p.get("source_cases_sha256")),
        "model_sha": p.get("model", {}).get("sha256"),
    }


def read_rq4_source(row: dict) -> dict:
    path = ROOT / row["source_result_path"]
    p = json.loads(path.read_text(encoding="utf-8"))
    marker_path = path.with_name("completion.json")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    stat = path.stat()
    if (int(marker.get("result_size_bytes", -1)) != stat.st_size
            or int(marker.get("result_mtime_ns", -1)) != stat.st_mtime_ns):
        raise ValueError(f"RQ4 source no longer matches its completion marker: {path}")
    found = bool(p.get("found"))
    if found != to_bool(row["NETP_contribution"]) or int(p["seed"]) != int(row["seed"]):
        raise ValueError(f"RQ4 CSV/source outcome mismatch: {path}")
    hashes = (p.get("mr_config_sha256"), p.get("rules_sha256"),
              p.get("source_cases_sha256"))
    if hashes != (row["mr_config_sha256"], row["rules_sha256"],
                  row["source_cases_sha256"]):
        raise ValueError(f"RQ4 CSV/source hash mismatch: {path}")
    resources = p.get("resource_usage", {})
    cpu = resources.get("process_cpu_seconds")
    if cpu is None:
        raise ValueError(f"Missing RQ4 process CPU time: {path}")
    return {
        "found": found, "tff": float(p["TFF_seconds"]) if found else None,
        "iff": int(p["IFF_candidate_pairs"]) if found else None,
        "cpu": float(cpu), "seed": int(p["seed"]),
        "budget": int(p["budget_candidate_pairs"]), "hashes": hashes,
    }


def main() -> None:
    with RQ4_CSV.open(encoding="utf-8-sig", newline="") as f:
        raw_rq4 = list(csv.DictReader(f))
    rq4_csv = {}
    for r in raw_rq4:
        if r["algorithm"] != "SA-TCG":
            continue
        # Use the dedicated, independent-transition-stream profile for MR4/5;
        # use the primary profile for the remaining MRs.
        expected_profile = ("mr45_independent_transition_streams"
                            if r["MR"] in {"MR4", "MR5"}
                            else "primary_common_noise")
        if r["profile"] != expected_profile or r["record_status"] != "complete_validated":
            continue
        key = (r["environment"], r["MR"], r["mutant_id"])
        if key in rq4_csv:
            raise ValueError(f"Duplicate validated RQ4 task: {key}")
        rq4_csv[key] = r

    star_paths = {}
    for env in ENVS:
        for mr in MRS:
            for p in star_base(env, mr).glob(f"*/{mr}/run_01_seed*/result.json"):
                if not RUN_RE.fullmatch(p.parent.name):
                    continue
                mutant = p.parents[2].name
                key = (env, mr, mutant)
                if key in star_paths:
                    raise ValueError(f"Duplicate RQ5* task: {key}")
                star_paths[key] = p

    # Parse each of the RQ5* result files once; worker count is intentionally
    # modest because unsuccessful searches may contain long histories.
    keys_paths = [(k, p) for k, p in star_paths.items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        parsed = list(pool.map(lambda kp: read_star(kp[1]), keys_paths))
    star = {kp[0]: row for kp, row in zip(keys_paths, parsed)}
    rq4_keys_paths = [(k, r) for k, r in rq4_csv.items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rq4_parsed = list(pool.map(lambda kr: read_rq4_source(kr[1]), rq4_keys_paths))
    rq4 = {kr[0]: row for kr, row in zip(rq4_keys_paths, rq4_parsed)}

    cells = []
    task_pairs = []
    for env in ENVS:
        for mr in MRS:
            keys = sorted(k for k in set(rq4) & set(star) if k[0] == env and k[1] == mr)
            if not keys:
                cells.append({"environment": env, "MR": mr, "paired_runs": 0,
                              "status": "no_validated_RQ4_pair"})
                continue
            arows, brows = [], []
            for key in keys:
                a, b = rq4[key], star[key]
                if int(a["seed"]) != b["seed"] or int(a["budget"]) != b["budget"]:
                    raise ValueError(f"Seed/budget mismatch: {key}")
                if a["hashes"] != b["hashes"]:
                    raise ValueError(f"MR/rule/source-case hash mismatch: {key}")
                a_found = a["found"]
                a_tff, a_iff, a_cpu = a["tff"], a["iff"], a["cpu"]
                if a_found and (a_tff is None or a_iff is None):
                    raise ValueError(f"RQ4 success lacks TFF/IFF: {key}")
                arows.append({"found": a_found, "tff": a_tff, "iff": a_iff, "cpu": a_cpu})
                brows.append(b)
                task_pairs.append((env, mr, arows[-1], b))
            n = len(keys)
            a_success = [x for x in arows if x["found"]]
            b_success = [x for x in brows if x["found"]]
            both = [(x, y) for x, y in zip(arows, brows) if x["found"] and y["found"]]
            cells.append({
                "environment": env, "MR": mr, "paired_runs": n,
                "RQ4_SA_NETP": len(a_success), "RQ4_SA_success_rate": len(a_success)/n,
                "RQ5_star_NETP": len(b_success), "RQ5_star_success_rate": len(b_success)/n,
                "NETP_delta_star_minus_SA_pp": 100*(len(b_success)-len(a_success))/n,
                "both_success_pairs": len(both),
                "RQ4_SA_TFF_both_success_s": mean(x["tff"] for x, _ in both) if both else None,
                "RQ5_star_TFF_both_success_s": mean(y["tff"] for _, y in both) if both else None,
                "RQ4_SA_IFF_both_success": mean(x["iff"] for x, _ in both) if both else None,
                "RQ5_star_IFF_both_success": mean(y["iff"] for _, y in both) if both else None,
                "RQ4_SA_CPU_mean_all_s": mean(x["cpu"] for x in arows),
                "RQ5_star_CPU_mean_all_s": mean(y["cpu"] for y in brows),
                "RQ4_SA_CPU_per_NETP_s": sum(x["cpu"] for x in arows)/len(a_success) if a_success else None,
                "RQ5_star_CPU_per_NETP_s": sum(y["cpu"] for y in brows)/len(b_success) if b_success else None,
                "status": "complete" if n == 120 else f"partial_{n}_of_120",
            })

    complete = [r for r in cells if r.get("status") == "complete"]
    paired_tff = [(x, y) for _, _, x, y in task_pairs if x["found"] and y["found"]]
    netp_sa = sum(r["RQ4_SA_NETP"] for r in complete)
    netp_star = sum(r["RQ5_star_NETP"] for r in complete)
    summary = {
        "complete_environment_mr_cells": len(complete),
        "expected_cells": 54,
        "paired_tasks": sum(r["paired_runs"] for r in complete),
        "methods": {
            "RQ4_SA-TCG": {
                "NETP": netp_sa,
                "success_rate": netp_sa/sum(r["paired_runs"] for r in complete),
                "TFF_success_only_pooled_s": mean(x["tff"] for _, _, x, _ in task_pairs if x["found"]),
                "IFF_success_only_pooled": mean(x["iff"] for _, _, x, _ in task_pairs if x["found"]),
                "CPU_mean_all_pooled_s": mean(x["cpu"] for _, _, x, _ in task_pairs),
                "CPU_per_NETP_pooled_s": sum(x["cpu"] for _, _, x, _ in task_pairs)/netp_sa,
            },
            "RQ5_SA-TCG_star": {
                "NETP": netp_star,
                "success_rate": netp_star/sum(r["paired_runs"] for r in complete),
                "TFF_success_only_pooled_s": mean(y["tff"] for _, _, _, y in task_pairs if y["found"]),
                "IFF_success_only_pooled": mean(y["iff"] for _, _, _, y in task_pairs if y["found"]),
                "CPU_mean_all_pooled_s": mean(y["cpu"] for _, _, _, y in task_pairs),
                "CPU_per_NETP_pooled_s": sum(y["cpu"] for _, _, _, y in task_pairs)/netp_star,
            },
            "paired_both_success": {
                "n": len(paired_tff),
                "RQ4_SA_TFF_s": mean(x["tff"] for x, _ in paired_tff),
                "RQ5_star_TFF_s": mean(y["tff"] for _, y in paired_tff),
                "RQ4_SA_IFF": mean(x["iff"] for x, _ in paired_tff),
                "RQ5_star_IFF": mean(y["iff"] for _, y in paired_tff),
            }
        },
        "excluded_or_partial_cells": [r for r in cells if r.get("status") != "complete"],
        "rq4_profile_rule": "primary_common_noise for MR1-MR3; mr45_independent_transition_streams for MR4/MR5",
        "output_dir": "",
    }
    out = ROOT / "RQ4_result" / f"sa_star_vs_rq4_sa_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    summary["output_dir"] = str(out)
    fields = list(cells[0].keys())
    with (out / "environment_mr_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(cells)
    with (out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
