from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


MR3_RELATIONS = ("MR3.1", "MR3.2", "MR3.3")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def build(raw_output: Path, output: Path) -> None:
    manifest = read_json(raw_output / "manifest.json")
    if manifest.get("split") != "evaluation":
        raise ValueError("MR3 eligibility must be built from held-out evaluation cases")
    policy = manifest.get("policy", {})
    if policy.get("kind") != "sb3":
        raise ValueError("MR3 eligibility must be generated with the original SB3 agent")
    eligible = {relation: [] for relation in MR3_RELATIONS}
    inapplicable = {relation: 0 for relation in MR3_RELATIONS}
    seen = {relation: set() for relation in MR3_RELATIONS}
    raw_file = raw_output / "raw_relation_values.jsonl"
    with raw_file.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            relation = row.get("relation")
            if relation not in eligible:
                continue
            case_id = str(row["case_id"])
            if case_id in seen[relation]:
                raise ValueError(f"Duplicate eligibility row: {relation}/{case_id}")
            seen[relation].add(case_id)
            if row.get("applicable", True):
                eligible[relation].append(case_id)
            else:
                inapplicable[relation] += 1
    expected = int(manifest["source_case_count"])
    for relation in MR3_RELATIONS:
        if len(seen[relation]) != expected:
            raise ValueError(
                f"Incomplete MR3 eligibility for {relation}: {len(seen[relation])}/{expected}")
    payload = {
        "protocol": "MR3 original-agent fixed eligibility v1",
        "uses_mutants": False,
        "selection_policy": "task-level terminal-class compatibility on the original agent",
        "source_cases": manifest["source_cases"],
        "source_cases_sha256": manifest["source_cases_sha256"],
        "original_policy": policy,
        "mode_comparison": manifest.get("assumption_compliance", {}).get(
            "mr3_mode_comparison", "exact"),
        "evaluation_case_count": expected,
        "eligible_case_ids": eligible,
        "eligible_counts": {relation: len(values) for relation, values in eligible.items()},
        "inapplicable_counts": inapplicable,
    }
    write_json(output, payload)
    print(json.dumps({
        "status": "ready", "output": str(output),
        "eligible_counts": payload["eligible_counts"],
        "uses_mutants": False,
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze held-out MR3 applicability using the original agent only")
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    build(arguments.raw_output.resolve(), arguments.output.resolve())


if __name__ == "__main__":
    main()
