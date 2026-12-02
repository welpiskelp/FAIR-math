"""Run E1-E4 on development cases: python -m fair_math.run_baselines."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from uuid import uuid4

from .corruption import TYPES, validate_corruption
from .evaluation import evaluate_answer
from .inference import call_model, make_provider, totals
from .prepare_data import digest, json_bytes
from .prompts import ACTIONS, PURPOSES, SUPPORTED_VERSIONS, build_prompt
from .validation import ROOT, validate_cases, validate_run, validate_schema

CORRUPTION_FIELDS = ("corruption_id", "error_type", "original_step", "corrupted_step", "step_index", "corrupted_prefix", "validated")


def read_verified(path, checksum):
    data = path.read_bytes()
    if digest(data) != checksum:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return data


def load_inputs(config, allowed_experiments=ACTIONS):
    validate_schema(config, "experiment_config")
    if config["frozen"]:
        from .freeze import verify_freeze
        verify_freeze(config)
    if config["split"] != "development":
        raise ValueError("Phase 3 runner permits development data only; held-out evaluation belongs to Phase 7")
    if config["model"] is None or config["prompt_version"] not in SUPPORTED_VERSIONS:
        raise ValueError("Configure a model and the supported prompt version")
    if any(e not in allowed_experiments for e in config["experiments"]):
        raise ValueError("Unsupported experiments for this runner")
    manifest_path = ROOT / config["dataset_manifest"]
    manifest = json.loads(read_verified(manifest_path, config["dataset_manifest_sha256"]))
    case_bytes = read_verified(manifest_path.parent / "development.jsonl", manifest["artifacts"]["development.jsonl"]["sha256"])
    cases = [json.loads(line) for line in case_bytes.decode("utf-8").splitlines()]
    validate_cases(cases)
    if any(c["split"] != "development" for c in cases) or sorted(c["problem_id"] for c in cases) != sorted(manifest["splits"]["development"]):
        raise ValueError("Development split mismatch")
    case_map = {c["problem_id"]: c for c in cases}
    report_path = ROOT / config["corruption_report"]
    report = json.loads(read_verified(report_path, config["corruption_report_sha256"]))
    if report["dataset_manifest_sha256"] != config["dataset_manifest_sha256"]:
        raise ValueError("Corruptions belong to a different dataset")
    corruption_bytes = read_verified(report_path.parent / "development.jsonl", report["artifact_sha256"]["development.jsonl"])
    corruptions = [json.loads(line) for line in corruption_bytes.decode("utf-8").splitlines()]
    if len({c["corruption_id"] for c in corruptions}) != len(corruptions):
        raise ValueError("Duplicate corruption IDs")
    for corruption in corruptions:
        if corruption["split"] != "development" or corruption["problem_id"] not in case_map:
            raise ValueError("Corruption is not a development case")
        validate_corruption(corruption, case_map[corruption["problem_id"]])
    return case_map, sorted(corruptions, key=lambda c: c["corruption_id"])


def select_corruptions(corruptions, per_type):
    if per_type is None:
        return corruptions
    if type(per_type) is not int or per_type < 1:
        raise ValueError("per_type must be a positive integer")
    chosen = []
    for error_type in TYPES:
        candidates = [c for c in corruptions if c["error_type"] == error_type]
        if len(candidates) < per_type:
            raise ValueError(f"Only {len(candidates)} development variants available for {error_type}")
        chosen.extend(candidates[:per_type])
    return sorted(chosen, key=lambda c: c["corruption_id"])


def run_case(provider, config, case, experiment, corruption=None, call_sink=None):
    if case["split"] != "development" or config["split"] != "development":
        raise ValueError("Held-out inference is disabled")
    if experiment not in ACTIONS:
        raise ValueError("Unsupported experiment")
    if experiment != "E1":
        if corruption is None:
            raise ValueError("Corrupted strategies require a validated corruption")
        validate_corruption(corruption, case)
    prompt = build_prompt(experiment, case["question"], corruption["corrupted_prefix"] if corruption else None,
                          config["prompt_version"])
    return execute_run(provider, config, case, experiment, corruption, prompt, PURPOSES[experiment],
                       ACTIONS[experiment], call_sink=call_sink)


def execute_run(provider, config, case, experiment, corruption, prompt, purpose, action,
                call_sink=None, detector_output=None, oracle_category=None, recovery_metadata=None):
    call = call_model(provider, prompt, config["model"], purpose)
    if call_sink:
        call_sink(call)
    success = call["status"] == "success"
    evaluation = (evaluate_answer(call["response"], case["gold_answer"]) if success else
                  {"extracted_answer": None, "parse_status": "NOT_RUN", "correct": None})
    record = {
        "schema_version": "1.2" if recovery_metadata is not None else "1.1", "run_id": str(uuid4()), "experiment_id": config["experiment_id"],
        "experiment": experiment, "problem_id": case["problem_id"], "split": case["split"],
        "config_sha256": digest(json_bytes(config)), "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": config["prompt_version"],
        "corruption": {key: corruption[key] for key in CORRUPTION_FIELDS} if experiment != "E1" else None,
        "detector_output": detector_output, "recovery_action": action,
        "policy_version": config["policy_version"] if recovery_metadata is not None else None,
        "oracle_category": oracle_category, "model_calls": [call], "generated_response": call["response"],
        "gold_answer": case["gold_answer"], **evaluation, "status": "completed" if success else "failed",
        "error": call["error"], "totals": totals([call]),
    }
    if recovery_metadata is not None:
        record["recovery_metadata"] = dict(recovery_metadata)
        record["recovery_metadata"]["total_latency_ms"] = round(
            call["latency_ms"] + recovery_metadata["detector_latency_ms"] + recovery_metadata["policy_latency_ms"], 3)
    validate_run(record)
    return record


def append_jsonl(handle, value):
    handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def summarize(records):
    calls = [call for record in records for call in record["model_calls"]]
    groups = {}
    for experiment in (*ACTIONS, "E5", "E6"):
        subset = [r for r in records if r["experiment"] == experiment]
        if not subset:
            continue
        groups[experiment] = {"runs": len(subset), "completed": sum(r["status"] == "completed" for r in subset),
                              "correct": sum(r["correct"] is True for r in subset),
                              "unparseable": sum(r["parse_status"] == "UNPARSEABLE" for r in subset),
                              "failed": sum(r["status"] == "failed" for r in subset)}
    return {"runs": len(records), "model_calls": len(calls), "experiments": groups, "totals": totals(calls),
            "total_latency_with_recovery_ms": round(sum(r.get("recovery_metadata", {}).get(
                "total_latency_ms", r["totals"]["latency_ms"]) for r in records), 3),
            "synthetic": any(c["usage_status"] == "synthetic" for c in calls),
            "usage_complete": all(c["usage_status"] == "reported" for c in calls),
            "all_runs_completed": all(r["status"] == "completed" for r in records)}


def run_batch(config, output_dir, per_type=1, provider=None, case_runner=run_case, allowed_experiments=ACTIONS):
    cases, corruptions = load_inputs(config, allowed_experiments)
    selected = select_corruptions(corruptions, per_type)
    provider = provider or make_provider(config)
    plan = []
    for experiment in config["experiments"]:
        if experiment == "E1":
            plan.extend((experiment, problem_id, None) for problem_id in sorted({c["problem_id"] for c in selected}))
        else:
            plan.extend((experiment, c["problem_id"], c) for c in selected)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_bytes(json_bytes(config))
    manifest = {"config_sha256": digest(json_bytes(config)), "per_type": per_type,
                "selected_corruption_ids": [c["corruption_id"] for c in selected], "planned_runs": len(plan),
                "code_sha256": {name: digest((ROOT / "fair_math" / name).read_bytes()) for name in
                                ("run_baselines.py", "run_recovery.py", "policy.py", "detector.py", "verification.py",
                                 "validation.py", "inference.py", "prompts.py", "evaluation.py")}}
    (output_dir / "batch_manifest.json").write_bytes(json_bytes(manifest))
    records = []
    with (output_dir / "calls.jsonl").open("x", encoding="utf-8", newline="\n") as call_log, (output_dir / "runs.jsonl").open("x", encoding="utf-8", newline="\n") as run_log:
        for experiment, problem_id, corruption in plan:
            record = case_runner(provider, config, cases[problem_id], experiment, corruption,
                              call_sink=lambda call: append_jsonl(call_log, call))
            append_jsonl(run_log, record)
            records.append(record)
            print(f"{experiment} {problem_id}: {record['status']} / {record['parse_status']}", flush=True)
    summary = summarize(records)
    (output_dir / "summary.json").write_bytes(json_bytes(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baselines.mock.json")
    parser.add_argument("--output-dir", type=Path, default=None, help="New directory only; existing runs are never overwritten")
    parser.add_argument("--per-type", type=int, default=1, help="Development variants per error type; default smoke test uses one each")
    parser.add_argument("--all-development", action="store_true", help="Use every eligible development variant")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output_dir or ROOT / "runs" / str(uuid4())
    summary = run_batch(config, output, None if args.all_development else args.per_type)
    print(json.dumps({"output_dir": str(output), **summary}, indent=2))
    if not summary["all_runs_completed"] or (not summary["synthetic"] and not summary["usage_complete"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
