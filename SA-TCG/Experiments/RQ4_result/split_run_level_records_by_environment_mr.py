"""Split the RQ4 run-level CSV into environment/MR folders without changing rows."""

import csv
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "rq4_run_level_records.csv"
OUTPUT = HERE / "by_environment_mr"
ENVIRONMENT_ORDER = (
    "CartPole", "LunarLander", "BipedalWalker", "Highway-Parking",
    "HalfCheetah", "FetchReachDense",
)
MR_ORDER = ("MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5")
PROFILE_ORDER = {"primary_common_noise": 0, "mr45_independent_transition_streams": 1}
ALGORITHM_ORDER = {"SA-TCG": 0, "Random": 1, "SimpleGA": 2}


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError("Expected input CSV: {}".format(SOURCE))

    grouped = defaultdict(list)
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"environment", "MR"}.issubset(reader.fieldnames):
            raise ValueError("The source CSV must include environment and MR columns")
        headers = reader.fieldnames
        for row in reader:
            grouped[(row["environment"], row["MR"])].append(row)

    expected_groups = [(env, mr) for env in ENVIRONMENT_ORDER for mr in MR_ORDER]
    unknown = sorted(set(grouped) - set(expected_groups))
    if unknown:
        raise ValueError("Unexpected environment/MR groups: {}".format(unknown))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for environment, relation in expected_groups:
        rows = grouped.get((environment, relation), [])
        rows.sort(key=lambda row: (
            PROFILE_ORDER.get(row.get("profile", ""), 99),
            ALGORITHM_ORDER.get(row.get("algorithm", ""), 99),
            row.get("mutant_id", ""), row.get("run_id", ""),
        ))
        folder = OUTPUT / environment / relation
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "run_records.csv"
        with target.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        manifest_rows.append({"environment": environment, "MR": relation,
                              "records": len(rows), "file": str(target.relative_to(HERE))})

    manifest_path = OUTPUT / "split_manifest.csv"
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["environment", "MR", "records", "file"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    total = sum(row["records"] for row in manifest_rows)
    if total != sum(len(rows) for rows in grouped.values()):
        raise AssertionError("Split row count does not reconcile to source CSV")
    print("Source rows: {}".format(total))
    print("Split folders: {}".format(len(manifest_rows)))
    print("Output: {}".format(OUTPUT))
    for environment in ENVIRONMENT_ORDER:
        count = sum(row["records"] for row in manifest_rows if row["environment"] == environment)
        print("{}: {}".format(environment, count))


if __name__ == "__main__":
    main()
