"""Development-only detector diagnostics: python -m fair_math.evaluate_detector."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .detector import SymbolicDetector, VERSION
from .prepare_data import digest, json_bytes
from .prepare_corruptions import jsonl
from .run_baselines import load_inputs
from .validation import ROOT, validate_schema

CATEGORIES = ("ARITHMETIC", "UNIT_CONVERSION", "NONE", "UNKNOWN")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(rows):
    matrix = {actual: {predicted: 0 for predicted in CATEGORIES} for actual in CATEGORIES}
    for row in rows:
        matrix[row["expected_category"]][row["prediction"]["category"]] += 1
    by_type = {}
    for category in CATEGORIES[:2]:
        tp = matrix[category][category]
        fp = sum(matrix[other][category] for other in CATEGORIES if other != category)
        fn = sum(matrix[category][other] for other in CATEGORIES if other != category)
        support = tp + fn
        localized = sum(r["expected_category"] == category and r["prediction"]["category"] == category and
                        r["prediction"]["step_index"] == r["expected_step_index"] for r in rows)
        by_type[category] = {"support": support, "true_positives": tp, "false_positives": fp, "false_negatives": fn,
                             "precision": ratio(tp, tp + fp), "recall": ratio(tp, support),
                             "correctly_localized": localized, "joint_classification_localization_recall": ratio(localized, support),
                             "localization_accuracy_on_true_positives": ratio(localized, tp)}
    positives = [r for r in rows if r["expected_category"] in CATEGORIES[:2]]
    negatives = [r for r in rows if r["expected_category"] == "NONE"]
    detected = lambda r: r["prediction"]["category"] in CATEGORIES[:2]
    tp = sum(detected(r) for r in positives)
    fp = sum(detected(r) for r in negatives)
    return {"confusion_matrix": matrix, "by_type": by_type,
            "binary_detection": {"true_positives": tp, "false_positives": fp, "false_negatives": len(positives) - tp,
                                 "precision": ratio(tp, tp + fp), "recall": ratio(tp, len(positives)),
                                 "clean_false_positive_rate": ratio(fp, len(negatives))},
            "unknown_count": sum(r["prediction"]["category"] == "UNKNOWN" for r in rows),
            "classification_accuracy": ratio(sum(r["prediction"]["category"] == r["expected_category"] for r in rows), len(rows))}


def evaluate(config, output_dir, detector=None):
    # This loader rejects held-out splits and checks source checksums. Labels are
    # used only below for scoring; the detector receives exactly two text strings.
    cases, corruptions = load_inputs(config)
    detector = detector or SymbolicDetector()
    inputs, seen_controls = [], set()
    for corruption in corruptions:
        source = cases[corruption["problem_id"]]
        inputs.append((source, corruption["corrupted_prefix"], corruption["corruption_id"],
                       "corrupted", corruption["error_type"], corruption["step_index"]))
        key = (source["problem_id"], corruption["original_prefix"])
        if key not in seen_controls:
            seen_controls.add(key)
            inputs.append((source, corruption["original_prefix"], "clean-" + digest((key[0] + "\n" + key[1]).encode())[:20],
                           "clean_control", "NONE", None))
    rows = []
    for source, prefix, evaluation_id, kind, expected, location in inputs:
        inspection = detector.inspect(source["question"], prefix)
        prediction = inspection["result"]
        validate_schema(prediction, "detector_output")
        rows.append({"evaluation_id": evaluation_id, "problem_id": source["problem_id"], "split": "development",
                     "kind": kind, "input": {"question": source["question"], "prefix": prefix},
                     "expected_category": expected, "expected_step_index": location, "prediction": prediction,
                     "findings": inspection["findings"], "verified_claims": inspection["verified_claims"],
                     "unsupported": inspection["unsupported"]})
    errors = {"false_positives": [r for r in rows if r["expected_category"] == "NONE" and r["prediction"]["category"] in CATEGORIES[:2]],
              "misses_or_misclassifications": [r for r in rows if r["expected_category"] in CATEGORIES[:2] and r["prediction"]["category"] != r["expected_category"]],
              "localization_errors": [r for r in rows if r["expected_category"] in CATEGORIES[:2] and r["prediction"]["category"] == r["expected_category"] and r["prediction"]["step_index"] != r["expected_step_index"]],
              "abstentions": [r for r in rows if r["prediction"]["category"] == "UNKNOWN"]}
    report = {"schema_version": "1.0", "detector_version": VERSION, "split": "development", "model_calls": 0,
              "dataset_manifest_sha256": config["dataset_manifest_sha256"], "corruption_report_sha256": config["corruption_report_sha256"],
              "code_sha256": {name: digest((ROOT / "fair_math" / name).read_bytes()) for name in ("detector.py", "verification.py", "evaluate_detector.py")},
              "counts": dict(Counter(r["kind"] for r in rows)), "unique_problems": len({r["problem_id"] for r in rows}),
              "metrics": metrics(rows), "error_counts": {name: len(values) for name, values in errors.items()},
              "limitations": ["Development diagnostics only; no held-out evaluation",
                              "Paired clean controls share problems with corrupted examples and are not independent samples",
                              "Only two eligible development unit-conversion cases",
                              "Generator and verifier share pure arithmetic primitives and a unit table; high scores do not establish general detection ability",
                              "NONE means no discrepancy in supported explicit claims, not verified natural-language reasoning",
                              "Unknown/unsupported claims are abstentions, not evidence of correctness"]}
    output_dir.mkdir(parents=True, exist_ok=False)
    predictions = jsonl(rows)
    report["predictions_sha256"] = digest(predictions)
    (output_dir / "predictions.jsonl").write_bytes(predictions)
    (output_dir / "errors.json").write_bytes(json_bytes(errors))
    (output_dir / "report.json").write_bytes(json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baselines.mock.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/phase4-development-final")
    args = parser.parse_args()
    report = evaluate(json.loads(args.config.read_text(encoding="utf-8")), args.output_dir)
    print(json.dumps({"counts": report["counts"], "metrics": report["metrics"], "error_counts": report["error_counts"]}, indent=2))


if __name__ == "__main__":
    main()
