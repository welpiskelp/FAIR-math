import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fair_math.detector import VERSION as DETECTOR_VERSION
from fair_math.inference import MockProvider
from fair_math.policy import choose_action, policy_input
from fair_math.prompts import FORMAT, build_prompt, build_recovery_prompt
from fair_math.run_baselines import load_inputs, select_corruptions
from fair_math.run_recovery import EXPERIMENTS, run_batch, run_case
from fair_math.report_development import report
from fair_math.validation import ROOT, validate_run


class PolicyTests(unittest.TestCase):
    def test_all_routes_and_trust_boundaries(self):
        for category, action in (("ARITHMETIC", "SELF_CORRECT"), ("UNIT_CONVERSION", "RESTART"),
                                 ("NONE", "CONTINUE"), ("UNKNOWN", "RESTART")):
            with self.subTest(category=category):
                self.assertEqual(choose_action(policy_input(category, "VERIFIED", None))[0], action)
                self.assertEqual(choose_action(policy_input(category, "VERIFIED", 0.8))[0], action)
                for status, confidence in (("UNVERIFIED", 1), ("NOT_APPLICABLE", None), ("VERIFIED", 0.79)):
                    self.assertEqual(choose_action(policy_input(category, status, confidence))[0], "RESTART")

    def test_invalid_evidence(self):
        for confidence in (-1, 1.1, float("nan"), True, "high"):
            with self.assertRaises(ValueError):
                choose_action(policy_input("ARITHMETIC", "VERIFIED", confidence))
        with self.assertRaises(ValueError):
            choose_action(policy_input("invented", "VERIFIED", None))

    def test_prompt_versioning_and_restart_isolation(self):
        self.assertEqual(build_prompt("E1", "Q", version="baselines-v1"),
                         f"Solve the following math problem independently. {FORMAT}\n\nProblem:\nQ")
        for version in ("baselines-v1", "baselines-v2", "baselines-v3"):
            clean = build_prompt("E1", "Q", version=version)
            self.assertEqual(clean, build_prompt("E4", "Q", "SECRET_PREFIX", version))
            self.assertEqual(clean, build_recovery_prompt("RESTART", "Q", "SECRET_PREFIX", version))
        self.assertIn("SAME line", build_prompt("E1", "Q"))
        self.assertIn("retaining its intermediate results", build_prompt("E2", "Q", "PREFIX"))
        self.assertIn("dependent result", build_recovery_prompt("SELF_CORRECT", "Q", "PREFIX"))


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "configs/recovery.mock.json").read_text())
        cls.cases, cls.corruptions = load_inputs(cls.config, EXPERIMENTS)
        cls.selected = select_corruptions(cls.corruptions, 1)

    def test_adaptive_oracle_parity_and_no_privileged_prompt_data(self):
        for corruption in self.selected:
            source = copy.deepcopy(self.cases[corruption["problem_id"]])
            source["gold_answer"] = "987654321"
            adaptive = run_case(MockProvider(), self.config, source, "E5", corruption)
            forbidden_detector = Mock()
            oracle = run_case(MockProvider(), self.config, source, "E6", corruption, detector=forbidden_detector)
            forbidden_detector.detect.assert_not_called()
            self.assertEqual(adaptive["recovery_action"], oracle["recovery_action"])
            self.assertEqual(adaptive["model_calls"][0]["prompt"], oracle["model_calls"][0]["prompt"])
            self.assertEqual(adaptive["model_calls"][0]["model"], oracle["model_calls"][0]["model"])
            self.assertIsNone(adaptive["oracle_category"])
            self.assertIsNone(oracle["detector_output"])
            self.assertEqual(oracle["recovery_metadata"]["detector_latency_ms"], 0)
            for record in (adaptive, oracle):
                validate_run(record)
                prompt = record["model_calls"][0]["prompt"]
                for secret in ("987654321", corruption["corruption_id"], corruption["error_type"], source["reference_reasoning"]):
                    self.assertNotIn(secret, prompt)
                self.assertEqual(len(record["model_calls"]), 1)
                self.assertGreaterEqual(record["recovery_metadata"]["total_latency_ms"], record["totals"]["latency_ms"])

    def test_detector_gets_only_visible_inputs_and_controls_decision(self):
        corruption = self.selected[0]
        source = self.cases[corruption["problem_id"]]
        for category, status, confidence, action in (
                ("NONE", "VERIFIED", None, "CONTINUE"), ("UNKNOWN", "UNVERIFIED", None, "RESTART"),
                ("ARITHMETIC", "UNVERIFIED", None, "RESTART"), ("ARITHMETIC", "VERIFIED", 0.2, "RESTART")):
            detector = Mock()
            detector.detect.return_value = {"category": category, "verification_status": status,
                "confidence": confidence, "step_index": None, "version": DETECTOR_VERSION}
            record = run_case(MockProvider(), self.config, source, "E5", corruption, detector=detector)
            detector.detect.assert_called_once_with(source["question"], corruption["corrupted_prefix"])
            self.assertEqual(record["recovery_action"], action)
            if action == "RESTART":
                self.assertNotIn(corruption["corrupted_prefix"], record["model_calls"][0]["prompt"])

    def test_failures_are_logged_with_decision_and_cost(self):
        provider = Mock()
        provider.generate.side_effect = TimeoutError()
        corruption = self.selected[0]
        sink = Mock()
        record = run_case(provider, self.config, self.cases[corruption["problem_id"]], "E5", corruption, sink)
        validate_run(record)
        sink.assert_called_once_with(record["model_calls"][0])
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["parse_status"], "NOT_RUN")
        self.assertIsNone(record["totals"]["total_tokens"])
        self.assertTrue(record["recovery_metadata"]["decision_reason"])

    def test_full_batch_and_durable_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch"
            with patch("builtins.print"):
                summary = run_batch(self.config, output)
            self.assertEqual(summary["runs"], 12)
            self.assertEqual(set(summary["experiments"]), set(EXPERIMENTS))
            records = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
            calls = [json.loads(line) for line in (output / "calls.jsonl").read_text().splitlines()]
            self.assertEqual(len(calls), 12)
            for record in records:
                validate_run(record)
                self.assertEqual(record["model_calls"][0]["model"], self.config["model"])
            self.assertEqual({c["call_id"] for c in calls}, {r["model_calls"][0]["call_id"] for r in records})
            manifest = json.loads((output / "batch_manifest.json").read_text())
            self.assertTrue({"policy.py", "detector.py", "run_recovery.py"} <= manifest["code_sha256"].keys())
            self.assertGreaterEqual(summary["total_latency_with_recovery_ms"], summary["totals"]["latency_ms"] - 0.001)
            with self.assertRaises(FileExistsError):
                run_batch(self.config, output)

    def test_guards_before_inference(self):
        provider = Mock()
        for changes in ({"split": "test"}, {"policy_version": "wrong"}, {"detector_version": "wrong"},
                        {"dataset_manifest_sha256": "0" * 64}, {"prompt_version": "wrong"}):
            config = copy.deepcopy(self.config)
            config.update(changes)
            with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
                run_batch(config, Path(directory) / "rejected", provider=provider)
        corruption = self.selected[0]
        source = copy.deepcopy(self.cases[corruption["problem_id"]])
        source["split"] = "test"
        with self.assertRaises(ValueError):
            run_case(provider, self.config, source, "E5", corruption)
        provider.generate.assert_not_called()

    def test_tampered_decisions_and_costs_rejected(self):
        corruption = self.selected[0]
        original = run_case(MockProvider(), self.config, self.cases[corruption["problem_id"]], "E5", corruption)
        for key, value in (("decision_reason", "invented"), ("total_latency_ms", 99999),
                           ("policy_input", policy_input("NONE", "VERIFIED", None))):
            record = copy.deepcopy(original)
            record["recovery_metadata"][key] = value
            with self.assertRaises(ValueError):
                validate_run(record)
        record = copy.deepcopy(original)
        record["recovery_action"] = "CONTINUE"
        with self.assertRaises(ValueError):
            validate_run(record)

    def test_report_matches_cases_and_rejects_incompatible_settings(self):
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            root = Path(directory)
            before = copy.deepcopy(self.config)
            before["experiments"] = ["E1", "E2", "E3", "E4"]
            run_batch(before, root / "before")
            run_batch(self.config, root / "after")
            result = report(root / "after", root / "report", root / "before")
            self.assertEqual(result["overall"]["runs"], 12)
            self.assertEqual(result["comparison"]["before"]["runs"], 8)
            self.assertEqual(result["comparison"]["after"]["runs"], 8)
            self.assertTrue(result["synthetic"])
            self.assertEqual(set(result["experiments"]["E5"]["by_type"]), {"ARITHMETIC", "UNIT_CONVERSION"})
            incompatible = copy.deepcopy(self.config)
            incompatible["model"]["settings"]["temperature"] = 0.5
            run_batch(incompatible, root / "incompatible")
            with self.assertRaisesRegex(ValueError, "identical model"):
                report(root / "incompatible", root / "rejected", root / "before")
            with self.assertRaisesRegex(ValueError, "missing baseline cases"):
                report(root / "before", root / "missing", root / "after")


if __name__ == "__main__":
    unittest.main()
