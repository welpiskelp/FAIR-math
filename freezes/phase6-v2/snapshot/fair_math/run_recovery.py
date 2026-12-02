"""Run E1-E6 development experiments: python -m fair_math.run_recovery."""
import argparse
import json
from pathlib import Path
import time
from uuid import uuid4

from .corruption import validate_corruption
from .detector import SymbolicDetector, VERSION as DETECTOR_VERSION
from .policy import VERSION as POLICY_VERSION, choose_action, policy_input
from .prompts import ACTIONS, build_recovery_prompt
from .run_baselines import execute_run, run_batch as baseline_batch, run_case as baseline_case
from .validation import ROOT

EXPERIMENTS = (*ACTIONS, "E5", "E6")


def check_config(config):
    if config["split"] != "development":
        raise ValueError("Held-out inference is disabled")
    if config.get("policy_version") != POLICY_VERSION or config.get("detector_version") != DETECTOR_VERSION:
        raise ValueError("Configure the supported detector and recovery policy versions")


def run_case(provider, config, case, experiment, corruption=None, call_sink=None, detector=None):
    check_config(config)
    if case["split"] != "development":
        raise ValueError("Held-out inference is disabled")
    if experiment in ACTIONS:
        return baseline_case(provider, config, case, experiment, corruption, call_sink)
    if experiment not in ("E5", "E6") or corruption is None:
        raise ValueError("Recovery requires E5/E6 and a validated corruption")
    validate_corruption(corruption, case)
    prefix = corruption["corrupted_prefix"]
    result, oracle_category, detector_ms = None, None, 0.0
    if experiment == "E5":
        start = time.perf_counter()
        result = (detector or SymbolicDetector()).detect(case["question"], prefix)
        detector_ms = round((time.perf_counter() - start) * 1000, 3)
        if result["version"] != config["detector_version"]:
            raise ValueError("Detector version mismatch")
        evidence = policy_input(result["category"], result["verification_status"], result["confidence"])
    else:
        # Oracle receives only the category. No true step location, original
        # reasoning, gold answer, or corrected prefix reaches policy or prompts.
        oracle_category = corruption["error_type"]
        evidence = policy_input(oracle_category, "VERIFIED", None)
    start = time.perf_counter()
    action, reason = choose_action(evidence)
    policy_ms = round((time.perf_counter() - start) * 1000, 3)
    prompt = build_recovery_prompt(action, case["question"], prefix, config["prompt_version"])
    metadata = {"policy_input": evidence, "decision_reason": reason,
                "detector_latency_ms": detector_ms, "policy_latency_ms": policy_ms}
    return execute_run(provider, config, case, experiment, corruption, prompt,
                       {"CONTINUE": "continue", "SELF_CORRECT": "correct", "RESTART": "restart"}[action],
                       action, call_sink, result, oracle_category, metadata)


def run_batch(config, output_dir, per_type=1, provider=None):
    check_config(config)
    return baseline_batch(config, output_dir, per_type, provider, run_case, EXPERIMENTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/recovery.live.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--per-type", type=int, default=1)
    parser.add_argument("--all-development", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output_dir or ROOT / "runs" / str(uuid4())
    summary = run_batch(config, output, None if args.all_development else args.per_type)
    print(json.dumps({"output_dir": str(output), **summary}, indent=2))
    if not summary["all_runs_completed"] or (not summary["synthetic"] and not summary["usage_complete"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
