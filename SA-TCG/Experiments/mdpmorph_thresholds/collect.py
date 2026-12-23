from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


RELATIONS = "MR1.1,MR1.2,MR1.3,MR2,MR3.1,MR3.2,MR3.3,MR4,MR5"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(config_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


def is_complete(output: Path, expected_cases: int, expected_sha256: str | None = None) -> bool:
    manifest_path = output / "manifest.json"
    results_path = output / "raw_relation_values.jsonl"
    if not manifest_path.exists() or not results_path.exists():
        return False
    manifest = read_json(manifest_path)
    return (manifest.get("split") == "threshold_train"
            and int(manifest.get("source_case_count", -1)) == expected_cases
            and int(manifest.get("result_row_count", -1)) == expected_cases * 9
            and (expected_sha256 is None or manifest.get("policy", {}).get("sha256") == expected_sha256))


def preserve_incomplete(output: Path) -> None:
    if output.exists():
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = output.with_name(output.name + f".incomplete_{stamp}")
        shutil.move(str(output), str(destination))
        print(f"PRESERVED incomplete output as {destination}", flush=True)


def execute_job(runner: Path, mr_config: Path, model: Path, policy_kind: str,
                output: Path, log: Path, expected_cases: int, expected_sha256: str | None) -> None:
    if is_complete(output, expected_cases, expected_sha256):
        print(f"SKIP complete {output.name}", flush=True)
        return
    preserve_incomplete(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(runner), "--config", str(mr_config),
               "--model", str(model), "--policy-kind", policy_kind,
               "--relations", RELATIONS, "--split", "threshold_train",
               "--output", str(output)]
    print(f"COLLECT {output.name}", flush=True)
    environment = os.environ.copy()
    environment.setdefault("PYTHONHASHSEED", "0")
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", env=environment)
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line); handle.flush()
        code = process.wait()
    if code:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        detail = "\n".join(tail)
        raise RuntimeError(f"MR collection failed for {model}; see {log}\nLast log lines:\n{detail}")
    if not is_complete(output, expected_cases, expected_sha256):
        raise RuntimeError(f"Collector produced incomplete output: {output}")


def collect(config_path: Path) -> None:
    config_path = config_path.resolve()
    config = read_json(config_path)
    expected_cases = int(config.get("expected_test_cases", 4000))
    if expected_cases != 4000:
        raise ValueError(f"Threshold training requires exactly 4000 original-agent test cases; got {expected_cases}")
    if bool(config.get("use_mutants", False)) or int(config.get("expected_mutants", 0)) != 0:
        raise ValueError("Threshold training is original-agent-only; mutant collection must remain disabled")
    runner = resolve(config_path, config["mr_runner"])
    mr_config = resolve(config_path, config["mr_config"])
    data_root = resolve(config_path, config.get("data_root", "data"))
    logs = resolve(config_path, config.get("logs_root", "logs"))
    original_model = resolve(config_path, config["original_model"])
    for path in (runner, mr_config, original_model):
        if not path.is_file():
            raise FileNotFoundError(path)
    execute_job(runner, mr_config, original_model, config.get("original_policy_kind", "sb3"),
                data_root / "original", logs / "original.log", expected_cases, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect raw MR scores for Section 6.4 Step-1 threshold training")
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    collect(arguments.config)


if __name__ == "__main__":
    main()
