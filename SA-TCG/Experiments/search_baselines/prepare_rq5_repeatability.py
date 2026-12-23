"""Original-agent MR4/MR5 calibration, with native stderr captured in logs."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


def run_step(name: str, command: list[str], log: Path, experiments: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(experiments)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    print(f"PREPARE {name}; log: {log}", flush=True)
    recent: list[str] = []
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, cwd=str(experiments.parent), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace")
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            recent.append(line.rstrip())
            recent = recent[-30:]
            if "completed " in line and "/4000" in line:
                try:
                    count = int(line.split("completed ", 1)[1].split("/", 1)[0])
                    if count % 100 == 0:
                        print(f"{name}: {count}/4000 source cases", flush=True)
                except (IndexError, ValueError):
                    pass
        code = process.wait()
    if code:
        raise RuntimeError(
            f"{name} failed with exit {code}; see {log}\n" + "\n".join(recent))
    print(f"COMPLETE {name}", flush=True)


def prepare(environment: str) -> None:
    experiments = Path(__file__).resolve().parents[1]
    root = experiments / environment / "mr_v2"
    profile = root / "profiles" / "repeatability"
    mr_config = root / "mr_config_repeatability.json"
    fit_config = profile / "fit_config.json"
    evaluation_config = profile / "evaluation_config.json"
    evaluation = json.loads(evaluation_config.read_text(encoding="utf-8"))
    model = (profile / evaluation["original_model"]).resolve()
    if not model.is_file():
        raise FileNotFoundError(model)
    logs = profile / "preparation_logs"

    raw = profile / "threshold_data" / "original"
    if not (raw / "manifest.json").is_file():
        if raw.exists():
            destination = raw.with_name(
                raw.name + ".incomplete_" + dt.datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8])
            raw.rename(destination)
            print(f"PRESERVED incomplete original data as {destination}", flush=True)
        run_step(
            f"{environment} ThresholdData",
            [sys.executable, "-u", "-m", "mdpmorph_v2.raw_runner",
             "--config", str(mr_config), "--model", str(model),
             "--policy-kind", evaluation.get("original_policy_kind", "sb3"),
             "--relations", "MR4,MR5", "--split", "threshold_train",
             "--output", str(raw)], logs / "threshold_data.log", experiments)
    else:
        print(f"SKIP complete {environment} ThresholdData", flush=True)

    rules = profile / "rules" / "suite_rules.json"
    if not rules.is_file():
        run_step(
            f"{environment} Fit",
            [sys.executable, "-u", "-m", "mdpmorph_v2.fit_suite_rules",
             "--config", str(fit_config)], logs / "fit.log", experiments)
    else:
        print(f"SKIP complete {environment} Fit", flush=True)

    validation = profile / "output" / "original_validation" / "original_validation.json"
    if not validation.is_file():
        for stage in ("original", "original_report"):
            run_step(
                f"{environment} {stage}",
                [sys.executable, "-u", "-m", "mdpmorph_v2.pipeline",
                 "--config", str(evaluation_config), "--stage", stage,
                 "--workers", "1"], logs / f"{stage}.log", experiments)
    else:
        print(f"SKIP complete {environment} original-agent validation", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", required=True)
    args = parser.parse_args()
    prepare(args.environment)


if __name__ == "__main__":
    main()
