from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ["CartPole", "LunarLander", "BipedalWalker", "Highway-Parking", "HalfCheetah", "FetchReachDense"]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve(config_path: Path, value: str) -> Path:
    return (config_path.parent / value).resolve()


def main() -> None:
    failures = []
    for environment in ENVIRONMENTS:
        root = ROOT / environment / "mr_v2"
        required = [root / "run.ps1", root / "case_selection.json",
                    root / "candidate_cases/config.json"]
        required += [root / f"mr_config_{profile}.json" for profile in ("small", "medium", "large", "compliant")]
        required += [root / "profiles" / profile / name
                     for profile in ("small", "medium", "large", "compliant")
                     for name in ("fit_config.json", "evaluation_config.json")]
        failures.extend(f"missing: {path}" for path in required if not path.is_file())
        selection_path = root / "case_selection.json"
        if selection_path.is_file():
            selection = read(selection_path)
            model = resolve(selection_path, selection["original_model"])
            if not model.is_file(): failures.append(f"missing original model: {model}")
        candidate_path = root / "candidate_cases/config.json"
        if candidate_path.is_file():
            candidate = read(candidate_path)
            if "trajectory_directory" in candidate:
                trajectory = resolve(candidate_path, candidate["trajectory_directory"])
                if not trajectory.is_dir(): failures.append(f"missing trajectory directory: {trajectory}")
        for profile in ("small", "medium", "large", "compliant"):
            evaluation_path = root / "profiles" / profile / "evaluation_config.json"
            if not evaluation_path.is_file(): continue
            evaluation = read(evaluation_path)
            for field in ("original_model", "model_level_manifest", "training_fault_manifest", "mr_config"):
                path = resolve(evaluation_path, evaluation[field])
                if not path.is_file(): failures.append(f"{environment}/{profile} missing {field}: {path}")
        print(f"OK static configuration: {environment}")
    if failures:
        raise SystemExit("\n".join(failures))
    print("All six v2 configurations passed static path validation.")


if __name__ == "__main__":
    main()
