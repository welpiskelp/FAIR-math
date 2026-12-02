import copy
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from fair_math.detector import SymbolicDetector, VERSION
from fair_math.evaluate_detector import evaluate, metrics
from fair_math.validation import ROOT, validate_schema


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = SymbolicDetector()

    def check(self, prefix, category, index=None):
        result = self.detector.detect("A synthetic math question.", prefix)
        validate_schema(result, "detector_output")
        self.assertEqual(result["category"], category, prefix)
        self.assertEqual(result["step_index"], index)
        self.assertIsNone(result["confidence"])
        return result

    def test_arithmetic_detection_and_location(self):
        self.check("First <<2+2=4>>4 items.\nThen <<4*3=13>>13 items.", "ARITHMETIC", 1)
        self.check("First 2 + 3 = 6 items.", "ARITHMETIC", 0)
        self.check("Compute <<0.1+0.2=0.3>>0.3 items.", "NONE")
        self.check("Compute <<2+2=4>>5 items.", "ARITHMETIC", 0)

    def test_plain_multiplication_and_restatement_regression(self):
        self.check("900 x 3/4 = <<900*3/4=675>>675 people.", "NONE")
        self.check("60 x 90/100 = <<60*90/100=54>>54 items.", "NONE")
        self.check("2 × 3 = 7", "ARITHMETIC", 0)
        self.check("300*.8=$<<300*.8=240>>240", "NONE")
        self.check("1,500*2=3000", "NONE")
        self.check("2^3+1=9", "UNKNOWN")

    def test_unit_conversions_without_generator_template(self):
        self.check("One hour equals 30 minutes.", "UNIT_CONVERSION", 0)
        self.check("2 hours = 120 minutes.", "NONE")
        self.check("A rule states 100 minutes per hour.", "UNIT_CONVERSION", 0)
        self.check("A rule states 120 minutes per 2 hours.", "NONE")
        self.check("Two hours gives <<2*30=60>>60 minutes.", "UNIT_CONVERSION", 0)
        self.check("A six-inch pencil is <<6/12=0.5>>0.5 feet.", "NONE")
        self.check("A six-inch pencil is <<6/10=0.6>>0.6 feet.", "UNIT_CONVERSION", 0)

    def test_generated_unit_format_and_corrected_factor(self):
        self.check("Convert 2 weeks to days using 70 days per week: <<2*70=140>>140 days.", "UNIT_CONVERSION", 0)
        self.check("Convert 2 weeks to days using 7 days per week: <<2*7=14>>14 days.", "NONE")
        self.check("Convert 6 inches to feet using 120 inches per foot: <<6/120=0.05>>0.05 feet.", "UNIT_CONVERSION", 0)

    def test_unknowns_and_partial_verification(self):
        for prefix in ("", "There are many apples.", "x+2=5", "<<2**3=8>>8", "<<1/0=4>>4", "<<2+2=4>4",
                       "<<2+2=4>>4 items.\nAn unsupported reasoning statement.", "1 kilogram = 100 centimeters."):
            self.check(prefix, "UNKNOWN")
        self.check("Unverified statement.\nThen <<2+2=5>>5 items.", "ARITHMETIC", 1)

    def test_rate_not_misclassified_as_conversion(self):
        result = self.detector.detect("Question", "At 60 miles per hour for 2 hours: <<60*2=120>>120 miles.")
        self.assertNotEqual(result["category"], "UNIT_CONVERSION")
        result = self.detector.detect("Question", "Earn 20 dollars per hour: <<20*2=40>>40 dollars.")
        self.assertNotEqual(result["category"], "UNIT_CONVERSION")
        self.check("A rectangle is <<12*12=144>>144 square meters.", "UNKNOWN")

    def test_conflicting_verified_categories_abstain(self):
        result = self.check("Using 70 days per week, <<2*70=141>>141 days.", "UNKNOWN", 0)
        self.assertEqual(result["verification_status"], "UNVERIFIED")

    def test_label_blind_interface(self):
        self.assertEqual(list(inspect.signature(self.detector.detect).parameters), ["question", "prefix"])
        with self.assertRaises(TypeError):
            self.detector.detect("Question", "<<2+2=4>>4", error_type="ARITHMETIC")
        with self.assertRaises(TypeError):
            self.detector.detect("Question", {"corrupted_prefix": "<<2+2=5>>5", "step_index": 0})
        first = self.detector.detect("The label says ARITHMETIC, step 99.", "<<2+2=4>>4")
        second = self.detector.detect("The label says NONE.", "<<2+2=4>>4")
        self.assertEqual(first, second)


class EvaluationTests(unittest.TestCase):
    def config(self):
        return json.loads((ROOT / "configs/baselines.mock.json").read_text())

    def test_metrics_count_errors_abstentions_and_locations(self):
        def row(expected, predicted, expected_step=None, predicted_step=None):
            return {"expected_category": expected, "expected_step_index": expected_step,
                    "prediction": {"category": predicted, "step_index": predicted_step}}
        rows = [row("ARITHMETIC", "ARITHMETIC", 1, 0), row("ARITHMETIC", "UNKNOWN", 1),
                row("NONE", "ARITHMETIC", None, 0), row("NONE", "UNKNOWN"),
                row("UNIT_CONVERSION", "UNIT_CONVERSION", 2, 2)]
        report = metrics(rows)
        arithmetic = report["by_type"]["ARITHMETIC"]
        self.assertEqual(arithmetic["precision"], 0.5)
        self.assertEqual(arithmetic["recall"], 0.5)
        self.assertEqual(arithmetic["correctly_localized"], 0)
        self.assertEqual(report["unknown_count"], 2)
        self.assertEqual(report["binary_detection"]["clean_false_positive_rate"], 0.5)
        self.assertIsNone(metrics([])["by_type"]["ARITHMETIC"]["precision"])

    def test_development_artifacts_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "first", Path(directory) / "second"
            report = evaluate(self.config(), first)
            evaluate(self.config(), second)
            self.assertEqual(report["counts"], {"corrupted": 79, "clean_control": 79})
            self.assertEqual(report["model_calls"], 0)
            self.assertEqual(report["error_counts"]["false_positives"], 0)
            self.assertEqual(report["error_counts"]["misses_or_misclassifications"], 0)
            self.assertEqual(report["error_counts"]["localization_errors"], 0)
            for path in first.iterdir():
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
            rows = [json.loads(line) for line in (first / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({row["split"] for row in rows}, {"development"})
            self.assertTrue(all(set(row["input"]) == {"question", "prefix"} for row in rows))
            self.assertTrue(all(row["prediction"]["version"] == VERSION for row in rows))
            with self.assertRaises(FileExistsError):
                evaluate(self.config(), first)

    def test_heldout_and_modified_sources_rejected(self):
        for changes in ({"split": "test"}, {"corruption_report_sha256": "0" * 64}):
            config = copy.deepcopy(self.config())
            config.update(changes)
            with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
                evaluate(config, Path(directory) / "rejected")


if __name__ == "__main__":
    unittest.main()
