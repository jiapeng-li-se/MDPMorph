"""Validate the pre-registered budget-200, stratified-24 search profile."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from mdpmorph_evaluation.pipeline import build_inventory
from mdpmorph_mrs.runner import read_json

from .batch_pipeline import select_mutants


ENVIRONMENTS = (
    "CartPole", "LunarLander", "BipedalWalker", "Highway-Parking",
    "HalfCheetah", "FetchReachDense",
)
METHODS = ("random_baseline", "simple_ga", "sa_tcg")


def main() -> None:
    experiments = Path(__file__).resolve().parents[1]
    report = {}
    for environment in ENVIRONMENTS:
        selections = {}
        distributions = {}
        for method in METHODS:
            root = experiments / environment / method
            config = read_json(root / "config.json")
            assert config["experiment_profile"] == "budget200_stratified24"
            assert int(config["candidate_budget"]) == 200
            assert int(config["independent_runs"]) == 10
            assert config["output_root"] == "output_budget200_stratified24"
            evaluation = (root / config["evaluation_config"]).resolve()
            selected = select_mutants(config, build_inventory(evaluation))
            assert len(selected) == 24
            identifiers = [item["mutant_id"] for item in selected]
            assert len(set(identifiers)) == 24
            selections[method] = identifiers
            distributions[method] = {
                "families": dict(Counter(item["family"] for item in selected)),
                "operators": dict(sorted(Counter(
                    f'{item["family"]}:{item["operator"]}'
                    for item in selected).items())),
                "muprl_levels": dict(sorted(Counter(
                    str(item.get("mutation_level")) for item in selected
                    if item["family"] == "muPRL").items())),
            }
        assert selections["random_baseline"] == selections["simple_ga"]
        assert selections["random_baseline"] == selections["sa_tcg"]
        expected = {"DeepMutation": 16, "muPRL": 8}
        assert distributions["random_baseline"]["families"] == expected
        report[environment] = {
            "selected_mutants": 24,
            "same_selection_for_all_methods": True,
            **distributions["random_baseline"],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
