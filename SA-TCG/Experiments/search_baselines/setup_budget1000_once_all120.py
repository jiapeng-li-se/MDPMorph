"""Create isolated full-mutant search configs for the 1,000-pair/one-run protocol."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


ENVIRONMENTS = (
    "FetchReachDense",
    "CartPole",
    "LunarLander",
    "HalfCheetah",
    "Highway-Parking",
    "BipedalWalker",
)

METHODS = (
    ("SA-TCG", "sa_tcg_tuned", "sa_tcg_budget1000_once_all120"),
    ("GlobalRandom", "global_random", "global_random_budget1000_once_all120"),
    ("SimpleGA", "simple_ga", "simple_ga_budget1000_once_all120"),
)

PROFILE = "budget1000_once_all120"


def main() -> None:
    experiments = Path(__file__).resolve().parents[1]
    created: list[str] = []
    for environment in ENVIRONMENTS:
        env_root = experiments / environment
        for method, source_name, destination_name in METHODS:
            source = env_root / source_name
            destination = env_root / destination_name
            destination.mkdir(parents=True, exist_ok=True)

            config = json.loads((source / "config.json").read_text(encoding="utf-8"))
            config.update({
                "method": method,
                "candidate_budget": 1000,
                "independent_runs": 1,
                "seed_base": 930000,
                "experiment_profile": PROFILE,
                "output_root": f"output_{PROFILE}",
                "logs_root": f"logs_{PROFILE}",
                "search_mutant_split": "evaluation",
                "case_split": "evaluation",
                "mutant_selection": {"mode": "all"},
                "prevalidated_inventory": (
                    "../mr_evaluation/output/evaluation_inventory.json"
                ),
                "protocol_extension": (
                    "All 120 held-out evaluation mutants; nine MRs; one independent "
                    "run; at most 1,000 candidate-pair evaluations per search."
                ),
            })
            notes = [
                str(note).replace("200-pair budget", "1,000-pair budget")
                for note in config.get("notes", [])
            ]
            notes.extend([
                "This profile is isolated from all budget-200 and legacy output trees.",
                "Every method uses all 80 DeepMutation and 40 muPRL evaluation mutants.",
                "The full inventory reuses the SHA-256-verified MR-evaluation manifest.",
                "Only one pre-registered run is executed for each mutant/MR combination.",
            ])
            config["notes"] = notes

            (destination / "config.json").write_text(
                json.dumps(config, indent=2), encoding="utf-8")
            launcher = source / "run.ps1"
            if not launcher.exists():
                # BipedalWalker uses the frozen balanced configuration added
                # for the six-environment sensitivity study; its generic SA
                # launcher remains in the environment's sa_tcg directory.
                launcher = env_root / "sa_tcg" / "run.ps1"
            shutil.copyfile(launcher, destination / "run.ps1")

            selection = source / "selection.json"
            if selection.exists():
                shutil.copyfile(selection, destination / "selection.json")
            created.append(str(destination))

    print(json.dumps({
        "profile": PROFILE,
        "candidate_budget": 1000,
        "independent_runs": 1,
        "mutants_per_environment": 120,
        "relations": 9,
        "environments": list(ENVIRONMENTS),
        "methods": [item[0] for item in METHODS],
        "created": created,
    }, indent=2))


if __name__ == "__main__":
    main()
