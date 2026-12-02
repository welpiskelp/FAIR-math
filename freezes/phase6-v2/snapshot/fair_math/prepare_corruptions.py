"""Build corruption artifacts offline: python -m fair_math.prepare_corruptions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .corruption import TYPES, VERSION, generate_case
from .prepare_data import digest, json_bytes
from .validation import ROOT, validate_cases


def jsonl(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8") for row in rows)


def prepare(dataset_dir, output_dir):
    manifest_bytes = (dataset_dir / "split_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    data = (dataset_dir / "cases.jsonl").read_bytes()
    if digest(data) != manifest["artifacts"]["cases.jsonl"]["sha256"]:
        raise ValueError("Dataset checksum mismatch")
    cases = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    validate_cases(cases)
    for split in ("development", "test"):
        if sorted(c["problem_id"] for c in cases if c["split"] == split) != sorted(manifest["splits"][split]):
            raise ValueError("Dataset split membership mismatch")
    records, eligibility = [], []
    for case in sorted(cases, key=lambda c: c["problem_id"]):
        generated, status = generate_case(case)
        records.extend(generated)
        eligibility.extend(status)
    if len({r["corruption_id"] for r in records}) != len(records):
        raise ValueError("Duplicate corruption IDs")
    counts = {}
    for split in ("overall", "development", "test"):
        counts[split] = {}
        for error_type in TYPES:
            rows = [e for e in eligibility if e["error_type"] == error_type and (split == "overall" or e["split"] == split)]
            reasons = Counter(e["exclusion_reason"] for e in rows if not e["eligible"])
            counts[split][error_type] = {"considered": len(rows), "eligible": sum(e["eligible"] for e in rows),
                                        "excluded": sum(not e["eligible"] for e in rows), "exclusion_reasons": dict(reasons)}
    report = {
        "schema_version": "1.0", "generator_version": VERSION,
        "dataset_manifest_sha256": digest(manifest_bytes), "dataset_sha256": digest(data),
        "total_source_cases": len(cases), "total_corruptions": len(records),
        "unique_eligible_problems": len({r["problem_id"] for r in records}),
        "counts": counts, "all_generated_records_validated": True,
        "selection": "First eligible intermediate line per problem and error type; deterministic; no model calls",
        "validation_scope": "Exact annotated arithmetic and explicit supported unit factors; reference semantics are trusted, not formally proved",
        "limitations": ["Unannotated or rounded prefix steps are excluded", "Final reasoning lines are never corrupted",
                        "Only explicit same-step quantity and unit conversions are eligible", "One problem may yield one variant of each error type"],
    }
    artifacts = {"corruptions.jsonl": jsonl(records), "eligibility.jsonl": jsonl(eligibility)}
    for split in ("development", "test"):
        artifacts[f"{split}.jsonl"] = jsonl([r for r in records if r["split"] == split])
    report["artifact_sha256"] = {name: digest(content) for name, content in artifacts.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (output_dir / name).write_bytes(content)
    (output_dir / "validation_report.json").write_bytes(json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/corruptions")
    args = parser.parse_args()
    report = prepare(args.dataset_dir, args.output_dir)
    print(json.dumps({"total_corruptions": report["total_corruptions"], "counts": report["counts"]}, indent=2))


if __name__ == "__main__":
    main()
