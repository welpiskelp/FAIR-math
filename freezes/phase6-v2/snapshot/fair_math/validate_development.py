"""Audit full offline coverage and live development evidence before freezing."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from .detector import SymbolicDetector
from .evaluation import evaluate_answer
from .evaluate_detector import evaluate as evaluate_detector
from .freeze import model_identity, validation_files
from .prepare_data import digest, json_bytes
from .prompts import build_prompt, build_recovery_prompt
from .report_development import metrics, read_batch
from .run_baselines import load_inputs, select_corruptions, summarize
from .run_recovery import EXPERIMENTS
from .validation import ROOT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_detector(directory, config):
    # Rebuild expected labels, clean controls, predictions and metrics from the
    # verified development sources rather than trusting saved report metadata.
    detector_config = dict(config, experiments=["E1", "E2", "E3", "E4"])
    with tempfile.TemporaryDirectory() as temporary:
        rebuilt = Path(temporary) / "detector"
        report = evaluate_detector(detector_config, rebuilt)
        for name in ("report.json", "predictions.jsonl", "errors.json"):
            require((directory / name).read_bytes() == (rebuilt / name).read_bytes(),
                    f"Detector evidence does not reproduce: {name}")
    return report


def audit_batch(directory, synthetic):
    config, records = read_batch(directory)
    cases, corruptions = load_inputs(config, EXPERIMENTS)
    manifest = json.loads((directory / "batch_manifest.json").read_text(encoding="utf-8"))
    selected = select_corruptions(corruptions, manifest["per_type"])
    expected = {(e, c["problem_id"], None if e == "E1" else c["corruption_id"])
                for e in EXPERIMENTS for c in selected}
    actual = {(r["experiment"], r["problem_id"], r["corruption"]["corruption_id"] if r["corruption"] else None) for r in records}
    require(actual == expected, "Incomplete E1-E6 coverage")
    require(manifest["selected_corruption_ids"] == [c["corruption_id"] for c in selected], "Corruption selection mismatch")
    require({c["error_type"] for c in selected} == {"ARITHMETIC", "UNIT_CONVERSION"}, "Both corruption types are required")
    if synthetic:
        require(manifest["per_type"] is None and len(selected) == len(corruptions), "Full offline coverage required")
    raw_calls = [json.loads(line) for line in (directory / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    call_map = {c["call_id"]: c for c in raw_calls}
    require(len(call_map) == len(raw_calls) == len(records), "Missing or duplicate call logs")
    source_corruptions = {c["corruption_id"]: c for c in selected}
    for record in records:
        source = cases[record["problem_id"]]
        require(record["gold_answer"] == source["gold_answer"], "Gold answer mismatch")
        require(len(record["model_calls"]) == 1, "Unexpected auxiliary calls")
        call = record["model_calls"][0]
        require(call_map.get(call["call_id"]) == call, "Call log mismatch")
        require(call["usage_status"] == ("synthetic" if synthetic else "reported"), "Incomplete or inappropriate usage")
        require(record["status"] == "completed" and call["status"] == "success", "Unresolved generation failure")
        require(call["response"] == record["generated_response"], "Response mismatch")
        result = evaluate_answer(call["response"], source["gold_answer"])
        require(result == {k: record[k] for k in result}, "Stale answer evaluation")
        prefix = None
        if record["corruption"]:
            corruption = source_corruptions[record["corruption"]["corruption_id"]]
            require(all(corruption[k] == v for k, v in record["corruption"].items()), "Corruption metadata mismatch")
            prefix = corruption["corrupted_prefix"]
        if record["experiment"] in ("E5", "E6"):
            prompt = build_recovery_prompt(record["recovery_action"], source["question"], prefix, config["prompt_version"])
            require(record["policy_version"] == config["policy_version"], "Policy version mismatch")
            if record["experiment"] == "E5":
                require(record["detector_output"] == SymbolicDetector().detect(source["question"], prefix), "Detector replay mismatch")
        else:
            prompt = build_prompt(record["experiment"], source["question"], prefix, config["prompt_version"])
        require(call["prompt"] == prompt, "Prompt reconstruction mismatch")
    stored_summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    require(stored_summary == summarize(records), "Summary accounting mismatch")
    return config, records, {"overall": metrics(records), "synthetic": synthetic,
        "eligible_corruptions": len(selected), "types": dict(Counter(c["error_type"] for c in selected)),
        "experiments": {e: metrics([r for r in records if r["experiment"] == e]) for e in EXPERIMENTS}}


def validate(live_dir, offline_dir, detector_dir, tests_path, output_dir):
    live_config, live, live_summary = audit_batch(live_dir, False)
    offline_config, _, offline_summary = audit_batch(offline_dir, True)
    for field in ("prompt_version", "detector_version", "policy_version", "dataset_manifest_sha256", "corruption_report_sha256"):
        require(live_config[field] == offline_config[field], "Offline/live design mismatch")
    require(all(r["parse_status"] == "PARSED" for r in live), "Review live unparseable responses before freezing")
    detector = audit_detector(detector_dir, live_config)
    require(detector["counts"]["corrupted"] == offline_summary["eligible_corruptions"], "Detector coverage incomplete")
    tests = json.loads(tests_path.read_text(encoding="utf-8"))
    require(tests["exit_code"] == 0 and tests["tests_run"] >= 60 and tests["successful"], "Passing test evidence required")
    tested_files = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes())
                    for pattern in ("fair_math/*.py", "tests/*.py", "schemas/*.json") for p in ROOT.glob(pattern)}
    require(tests["code_sha256"] == tested_files, "Code changed after tests or test inventory is incomplete")
    evidence = {}
    for directory in (live_dir, offline_dir, detector_dir):
        for path in directory.iterdir():
            if path.is_file():
                evidence[path.relative_to(ROOT).as_posix()] = digest(path.read_bytes())
    evidence[tests_path.relative_to(ROOT).as_posix()] = digest(tests_path.read_bytes())
    report = {"status": "PASS", "source_config_sha256": digest(json_bytes(live_config)),
        "model_identity": model_identity(live_config), "live": live_summary, "offline": offline_summary,
        "detector": {"counts": detector["counts"], "metrics": detector["metrics"], "errors": detector["error_counts"]},
        "tests": tests, "evidence_sha256": evidence, "validated_files_sha256": validation_files(),
        "unresolved_pipeline_failures": [],
        "decisions": {"prompts": "Retain baselines-v3 following development refinements", "parser": "Freeze horizontal-whitespace marker fix with exact rational scoring",
                      "policy": "Retain recovery-v1 and 0.8 threshold; symbolic verified evidence does not require a probability",
                      "continuation": "Preserve E2 even when it propagates errors; no answer replacement", "analysis": "configs/analysis.json"},
        "limitations": ["Full development coverage is offline/synthetic; live coverage is four development cases across all six strategies.",
                        "Wrong model answers are outcomes, not pipeline failures or grounds for exclusion.",
                        "Final-answer accuracy does not certify reasoning correctness or compliance with the E2 continuation instruction.",
                        "Only two development unit-conversion cases; detector abstentions on unsupported clean claims are expected.",
                        "No held-out inference has been performed; freeze verification must precede Phase 7."]}
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "report.json").write_bytes(json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("live-dir", "offline-dir", "detector-dir", "tests-path", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    report = validate(*(path.resolve() for path in (args.live_dir, args.offline_dir, args.detector_dir, args.tests_path, args.output_dir)))
    print(json.dumps({"status": report["status"], "live": report["live"]["overall"], "offline_runs": report["offline"]["overall"]["runs"]}, indent=2))


if __name__ == "__main__":
    main()
