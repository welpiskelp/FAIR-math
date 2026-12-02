"""Prepare reproducible GSM8K splits: python -m fair_math.prepare_data."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

from .validation import ROOT, validate_cases


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def parse_source(data, source_split):
    cases = []
    for index, line in enumerate(data.decode("utf-8").splitlines()):
        row = json.loads(line)
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Missing question at {source_split}:{index}")
        answer = row.get("answer")
        if not isinstance(answer, str) or answer.count("####") != 1:
            raise ValueError(f"Invalid answer delimiter at {source_split}:{index}")
        reasoning, gold = (part.strip() for part in answer.split("####"))
        if not reasoning or not re.fullmatch(r"-?\d+(?:,\d{3})*(?:\.\d+)?", gold):
            raise ValueError(f"Invalid reasoning or numeric answer at {source_split}:{index}")
        cases.append({
            "problem_id": f"gsm8k-{source_split}-{index:05d}",
            "question": row["question"].strip(),
            "reference_reasoning": reasoning,
            "gold_answer": gold.replace(",", ""),
            "split": "development" if source_split == "train" else "test",
            "source": {"dataset": "gsm8k", "configuration": "main", "split": source_split, "row_index": index},
        })
    validate_cases(cases)
    return cases


def select_cases(cases, count, seed):
    if type(count) is not int or not 0 < count <= len(cases):
        raise ValueError("Sample count must be positive and no larger than the source")
    # Hash ranking is stable across Python versions and independent of input order.
    return sorted(cases, key=lambda c: (digest(f"{seed}:{c['problem_id']}".encode()), c["problem_id"]))[:count]


def prepare(config, raw_dir, output_dir, download=False):
    if type(config["seed"]) is not int:
        raise ValueError("Seed must be an integer")
    selected, sources = [], {}
    raw_dir.mkdir(parents=True, exist_ok=True)
    for source_split, count_key in (("train", "development_count"), ("test", "test_count")):
        url = f"https://raw.githubusercontent.com/openai/grade-school-math/{config['source_revision']}/grade_school_math/data/{source_split}.jsonl"
        path = raw_dir / f"{source_split}.jsonl"
        if download:
            with urlopen(url, timeout=60) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        if digest(data) != config["source_sha256"][source_split]:
            raise ValueError(f"Source checksum mismatch: {source_split}")
        cases = parse_source(data, source_split)
        selected.extend(select_cases(cases, config[count_key], config["seed"]))
        sources[source_split] = {"url": url, "sha256": digest(data), "row_count": len(cases)}
        if download:
            path.write_bytes(data)
    selected.sort(key=lambda c: c["problem_id"])
    validate_cases(selected)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for filename, rows in (("cases.jsonl", selected), ("development.jsonl", [c for c in selected if c["split"] == "development"]), ("test.jsonl", [c for c in selected if c["split"] == "test"])):
        data = b"".join((json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8") for c in rows)
        (output_dir / filename).write_bytes(data)
        artifacts[filename] = {"sha256": digest(data), "count": len(rows)}
    manifest = {
        "schema_version": "1.0", "configuration": config, "sources": sources,
        "selection_algorithm": "sha256(seed:problem_id) ascending; take count per official source split",
        "artifacts": artifacts,
        "splits": {split: [c["problem_id"] for c in selected if c["split"] == split] for split in ("development", "test")},
    }
    (output_dir / "split_manifest.json").write_bytes(json_bytes(manifest))
    report = {"valid": True, "total_cases": len(selected), "unique_ids": len({c["problem_id"] for c in selected}), "disjoint_splits": True, "unique_questions": True, "required_fields_valid": True, "counts": {s: len(ids) for s, ids in manifest["splits"].items()}}
    (output_dir / "validation_report.json").write_bytes(json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download pinned sources; otherwise use the local cache")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dataset.json")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    print(json.dumps(prepare(json.loads(args.config.read_text(encoding="utf-8")), args.raw_dir, args.output_dir, args.download), indent=2))


if __name__ == "__main__":
    main()
