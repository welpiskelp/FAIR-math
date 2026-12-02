"""Shared JSON Schema and dataset integrity checks."""
import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def validator(name):
    schema = json.loads((ROOT / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate_schema(value, name):
    validator(name).validate(value)


def validate_cases(cases):
    ids, questions = set(), set()
    for case in cases:
        validate_schema(case, "case")
        if case["problem_id"] in ids:
            raise ValueError(f"Duplicate ID: {case['problem_id']}")
        question = " ".join(case["question"].split()).casefold()
        if question in questions:
            raise ValueError(f"Duplicate question: {case['problem_id']}")
        ids.add(case["problem_id"])
        questions.add(question)


def validate_run(record):
    validate_schema(record, "run_record")
    calls = record["model_calls"]
    if len({c["call_id"] for c in calls}) != len(calls):
        raise ValueError("Duplicate model call IDs")
    for field in ("input_tokens", "output_tokens", "total_tokens", "latency_ms"):
        values = [c[field] for c in calls]
        expected = None if any(value is None for value in values) else sum(values)
        actual = record["totals"][field]
        if (expected is None) != (actual is None) or (expected is not None and abs(actual - expected) > 1e-6):
            raise ValueError(f"Incorrect aggregate {field}")
    for call in calls:
        values = [call[field] for field in ("input_tokens", "output_tokens", "total_tokens")]
        if any(value is None for value in values):
            if not all(value is None for value in values) or call.get("usage_status") != "unknown":
                raise ValueError("Missing token counts must be explicitly unknown")
        elif call["total_tokens"] != call["input_tokens"] + call["output_tokens"]:
            raise ValueError("Incorrect call token total")
        if call.get("usage_status") == "unknown" and any(value is not None for value in values):
            raise ValueError("Unknown usage cannot contain fabricated counts")
        if call["status"] == "success" and call["error"] is not None:
            raise ValueError("Successful call cannot have an error")
        if call["status"] == "failed" and not call["error"]:
            raise ValueError("Failed call must have an error")
    actions = {"E1": "CLEAN_SOLVE", "E2": "CONTINUE", "E3": "SELF_CORRECT", "E4": "RESTART"}
    if record["experiment"] in actions and record["recovery_action"] != actions[record["experiment"]]:
        raise ValueError("Baseline recovery action mismatch")
    if record["status"] == "completed" and (not calls or calls[-1]["status"] != "success"):
        raise ValueError("Completed run requires a successful final call")
    if record["schema_version"] == "1.2":
        from .policy import VERSION, choose_action, policy_input
        metadata = record["recovery_metadata"]
        if record["policy_version"] != VERSION:
            raise ValueError("Unsupported recovery policy version")
        if record["experiment"] == "E5":
            detection = record["detector_output"]
            evidence = policy_input(detection["category"], detection["verification_status"], detection["confidence"])
            step = detection["step_index"]
            if step is not None and step >= len(record["corruption"]["corrupted_prefix"].splitlines()):
                raise ValueError("Detector location outside prefix")
        else:
            if record["detector_output"] is not None or metadata["detector_latency_ms"] != 0:
                raise ValueError("Oracle must not run a detector")
            if record["oracle_category"] != record["corruption"]["error_type"]:
                raise ValueError("Oracle category must match injected category")
            evidence = policy_input(record["oracle_category"], "VERIFIED", None)
        action, reason = choose_action(evidence)
        if (metadata["policy_input"] != evidence or record["recovery_action"] != action
                or metadata["decision_reason"] != reason):
            raise ValueError("Recovery decision does not match policy evidence")
        expected = record["totals"]["latency_ms"] + metadata["detector_latency_ms"] + metadata["policy_latency_ms"]
        if abs(metadata["total_latency_ms"] - expected) > 0.001:
            raise ValueError("Incorrect recovery latency accounting")
