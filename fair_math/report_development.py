"""Summarize saved development runs without making model calls or rescoring outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .prepare_data import digest, json_bytes
from .validation import validate_run


def key(record):
    corruption = record["corruption"]
    return record["experiment"], record["problem_id"], corruption["corruption_id"] if corruption else None


def read_batch(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "batch_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    if config["split"] != "development" or not records:
        raise ValueError("A nonempty development batch is required")
    if (manifest["config_sha256"] != digest(json_bytes(config)) or manifest["planned_runs"] != len(records)
            or summary["runs"] != len(records)):
        raise ValueError("Incomplete batch or manifest mismatch")
    for record in records:
        validate_run(record)
        if record["split"] != "development" or record["config_sha256"] != digest(json_bytes(config)):
            raise ValueError("Run/config integrity mismatch")
        if record["prompt_version"] != config["prompt_version"] or any(
                call["model"] != config["model"] for call in record["model_calls"]):
            raise ValueError("Run settings do not match configuration")
    if len({key(r) for r in records}) != len(records):
        raise ValueError("Duplicate experiment/case records")
    return config, records


def metrics(records):
    n = len(records)
    correct = sum(r["correct"] is True for r in records)
    parsed = sum(r["parse_status"] == "PARSED" for r in records)
    tokens = [r["totals"]["total_tokens"] for r in records]
    return {"runs": n, "correct": correct, "accuracy": correct / n if n else None,
            "parsed": parsed, "parse_rate": parsed / n if n else None,
            "failed": sum(r["status"] == "failed" for r in records),
            "total_tokens": None if None in tokens else sum(tokens),
            "model_latency_ms": round(sum(r["totals"]["latency_ms"] for r in records), 3),
            "latency_with_recovery_ms": round(sum(r.get("recovery_metadata", {}).get(
                "total_latency_ms", r["totals"]["latency_ms"]) for r in records), 3),
            "actions": dict(Counter(r["recovery_action"] for r in records))}


def report(candidate_dir, output_dir, baseline_dir=None):
    config, records = read_batch(candidate_dir)
    result = {"split": "development", "candidate_dir": str(candidate_dir),
              "model": config["model"], "prompt_version": config["prompt_version"],
              "synthetic": any(c["usage_status"] == "synthetic" for r in records for c in r["model_calls"]),
              "overall": metrics(records), "experiments": {}, "comparison": None,
              "limitations": ["Small development sample used for prompt refinement; not held-out evidence.",
                              "Accuracy counts failed and unparseable runs as not correct.",
                              "Formatting improvements can increase scored accuracy without improving mathematical reasoning.",
                              "The oracle knows only the category; it is not guaranteed to solve the problem.",
                              "Latency includes local model loading and varies with caching and machine load."]}
    for experiment in sorted({r["experiment"] for r in records}):
        subset = [r for r in records if r["experiment"] == experiment]
        result["experiments"][experiment] = {"overall": metrics(subset), "by_type": {}}
        for category in sorted({r["corruption"]["error_type"] for r in subset if r["corruption"]}):
            result["experiments"][experiment]["by_type"][category] = metrics(
                [r for r in subset if r["corruption"]["error_type"] == category])
    if baseline_dir is not None:
        before_config, before = read_batch(baseline_dir)
        for field in ("model", "transport", "dataset_manifest_sha256", "corruption_report_sha256"):
            if config.get(field) != before_config.get(field):
                raise ValueError(f"Comparison requires identical {field}")
        candidate = {key(r): r for r in records}
        if not {key(r) for r in before} <= candidate.keys():
            raise ValueError("Candidate is missing baseline cases")
        after = [candidate[key(r)] for r in before]
        result["comparison"] = {"baseline_dir": str(baseline_dir), "baseline_prompt_version": before_config["prompt_version"],
                                "scope": "Exact matched experiment/problem/corruption keys", "before": metrics(before),
                                "after": metrics(after)}
    result["errors"] = [{"experiment": r["experiment"], "problem_id": r["problem_id"],
                         "corruption_id": r["corruption"]["corruption_id"] if r["corruption"] else None,
                         "parse_status": r["parse_status"], "extracted_answer": r["extracted_answer"],
                         "gold_answer": r["gold_answer"], "error": r["error"]}
                        for r in records if r["correct"] is not True]
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "report.json").write_bytes(json_bytes(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", required=True, type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = report(args.candidate_dir, args.output_dir, args.baseline_dir)
    print(json.dumps({"overall": result["overall"], "comparison": result["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
