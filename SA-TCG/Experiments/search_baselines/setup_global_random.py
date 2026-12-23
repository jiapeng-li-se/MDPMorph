"""Create a random-only-stratum baseline without altering existing results."""

from __future__ import annotations

import json
from pathlib import Path


ENVIRONMENTS = (
    "FetchReachDense",
    "CartPole",
    "LunarLander",
    "HalfCheetah",
    "Highway-Parking",
    "BipedalWalker",
)


def main() -> None:
    experiments = Path(__file__).resolve().parents[1]
    created = []
    for environment in ENVIRONMENTS:
        env_root = experiments / environment
        source_dir = env_root / "random_baseline"
        destination = env_root / "global_random"
        destination.mkdir(parents=True, exist_ok=True)

        config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
        config.update({
            "method": "GlobalRandom",
            "protocol": (
                "uniform random sampling from the pre-registered random-only "
                "source-state stratum"
            ),
            "sampling_stratum": "random",
            "sampling_with_replacement": True,
            "experiment_profile": "budget200_random_only24",
            "output_root": "output_budget200_random_only24",
            "logs_root": "logs_budget200_random_only24",
            "notes": [
                "Samples only cases labelled random in the broad candidate archive.",
                "Boundary and diversity strata are excluded before sampling.",
                "Sampling is independent and uniform with replacement within the random stratum.",
                "The same held-out mutants, MR thresholds, 200-pair budget, and seeds are used.",
                "This is an additional baseline; it does not replace the original Random results.",
            ],
        })
        (destination / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8")
        (destination / "run.ps1").write_text(
            (source_dir / "run.ps1").read_text(encoding="utf-8"),
            encoding="utf-8")
        created.append(str(destination))

    print(json.dumps({
        "method": "GlobalRandom",
        "environments": list(ENVIRONMENTS),
        "created": created,
    }, indent=2))


if __name__ == "__main__":
    main()
