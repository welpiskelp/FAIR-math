import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from fair_math.evaluation import evaluate_answer, extract_answer
from fair_math.inference import ChatCompletionsProvider, MockProvider, call_model, totals
from fair_math.prompts import build_prompt
from fair_math.run_baselines import load_inputs, run_batch, run_case, select_corruptions
from fair_math.validation import ROOT, validate_run


class EvaluationTests(unittest.TestCase):
    def test_normalized_answers(self):
        samples = {"Work: 4+5=9\n#### $1,200.00": "1200", "Final answer: -0.50 dollars.": "-0.5",
                   "#### 3/4": "0.75", r"Therefore \boxed{\frac{1}{3}}": "1/3",
                   "#### .5": "0.5", "#### +2e3": "2000", "#### 50%": "50",
                   "#### −2": "-2", "#### 1\nRevision\n#### 2": "2", "42": "42"}
        for response, expected in samples.items():
            with self.subTest(response=response):
                self.assertEqual(extract_answer(response), expected)
                self.assertTrue(evaluate_answer(response, expected)["correct"])

    def test_ambiguous_or_missing_answers(self):
        samples = ("", "We used 4 boxes and 3 remain.", "Work\n7", "#### 1,23", "#### 2 or 3",
                   "#### 2+3", "#### NaN", "#### 1/0", "#### 1e999999", "#### 7\n#### unknown",
                   r"\boxed{3", "#### 4 apples and 2 oranges", "#### 1.2.3", "#### 1/", "#### 3-4")
        for response in samples:
            with self.subTest(response=response):
                result = evaluate_answer(response, "3")
                self.assertEqual(result["parse_status"], "UNPARSEABLE")
                self.assertIsNone(result["correct"])

    def test_exact_comparison(self):
        self.assertFalse(evaluate_answer("#### 0.333333", "1/3")["correct"])
        self.assertTrue(evaluate_answer("#### -0", "0")["correct"])
        self.assertFalse(evaluate_answer("#### 30", "3")["correct"])

    def test_empty_heading_does_not_consume_final_marker(self):
        for response in ("Work: 14 * 3 = 42 eggs\nFinal answer:  \n#### 42",
                         "Answer:\n\n#### 42", "Final answer:\r\n\t#### 42",
                         "####\n#### 42", "Final answer:\n#### -7.5"):
            expected = "-7.5" if "-7.5" in response else "42"
            self.assertEqual(extract_answer(response), expected)

    def test_final_invalid_marker_is_not_replaced_with_earlier_answer(self):
        for response in ("#### 42\nFinal answer:", "Final answer:\n#### unknown",
                         "Final answer:\n#### 42 or 43", "#### 42\n####",
                         "Final answer:\nThe calculation used 42 eggs."):
            self.assertEqual(evaluate_answer(response, "42")["parse_status"], "UNPARSEABLE")


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.model = {"provider": "openai_compatible", "model_id": "test-model",
                      "settings": {"temperature": 0, "top_p": 1, "max_output_tokens": 128, "seed": 42}}

    def payload(self, **changes):
        value = {"id": "response-123", "model": "resolved-model", "choices": [{"message": {"content": "#### 2"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}
        value.update(changes)
        return io.BytesIO(json.dumps(value).encode())

    def test_http_adapter_payload_and_usage(self):
        with patch.dict(os.environ, {"TEST_FAIR_MATH_KEY": "test-secret"}):
            provider = ChatCompletionsProvider(api_key_env="TEST_FAIR_MATH_KEY")
        with patch("fair_math.inference.urlopen", return_value=self.payload()) as request:
            call = call_model(provider, "Problem only", self.model, "solve")
        sent = json.loads(request.call_args.args[0].data)
        self.assertEqual(sent["messages"], [{"role": "user", "content": "Problem only"}])
        self.assertEqual(sent["max_completion_tokens"], 128)
        self.assertEqual(sent["seed"], 42)
        self.assertEqual(call["total_tokens"], 18)
        self.assertEqual(call["resolved_model"], "resolved-model")
        self.assertEqual(call["usage_status"], "reported")
        self.assertNotIn("test-secret", json.dumps(call))
        self.assertEqual(request.call_count, 1)

    def test_null_settings_are_omitted(self):
        self.model["settings"].update(temperature=None, top_p=None, seed=None)
        provider = ChatCompletionsProvider(base_url="http://127.0.0.1:8000/v1", token_parameter="max_tokens")
        with patch("fair_math.inference.urlopen", return_value=self.payload()) as request:
            call_model(provider, "Question", self.model, "solve")
        body = json.loads(request.call_args.args[0].data)
        self.assertTrue(all(field not in body for field in ("temperature", "top_p", "seed")))
        self.assertEqual(body["max_tokens"], 128)

    def test_failure_is_recorded_without_leaking_error_body(self):
        provider = ChatCompletionsProvider(base_url="http://localhost:8000/v1")
        failure = HTTPError(provider.url, 429, "test-secret", {}, io.BytesIO(b"test-secret"))
        with patch("fair_math.inference.urlopen", side_effect=failure) as request:
            call = call_model(provider, "Question", self.model, "solve")
        self.assertEqual(call["status"], "failed")
        self.assertIn("429", call["error"])
        self.assertIsNone(call["total_tokens"])
        self.assertNotIn("test-secret", json.dumps(call))
        self.assertEqual(request.call_count, 1)
        self.assertGreaterEqual(call["latency_ms"], 0)

    def test_missing_usage_and_truncated_response(self):
        provider = ChatCompletionsProvider(base_url="http://localhost:8000/v1")
        with patch("fair_math.inference.urlopen", return_value=self.payload(usage=None)):
            call = call_model(provider, "Question", self.model, "solve")
        self.assertEqual(call["usage_status"], "unknown")
        self.assertIsNone(totals([call])["total_tokens"])
        with patch("fair_math.inference.urlopen", return_value=self.payload(choices=[{"message": {"content": "#### 2"}, "finish_reason": "length"}])):
            call = call_model(provider, "Question", self.model, "solve")
        self.assertEqual(call["status"], "failed")
        self.assertEqual(call["total_tokens"], 18)
        self.assertEqual(call["response"], "#### 2")


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "configs/baselines.mock.json").read_text())
        cls.cases, cls.corruptions = load_inputs(cls.config)

    def test_prompt_isolation(self):
        question, prefix = "QUESTION_ONLY", "PREFIX_ONLY"
        for strategy in ("E1", "E4"):
            self.assertNotIn(prefix, build_prompt(strategy, question, prefix))
        self.assertEqual(build_prompt("E1", question), build_prompt("E4", question, prefix))
        for strategy in ("E2", "E3"):
            self.assertIn(prefix, build_prompt(strategy, question, prefix))
        corruption = self.corruptions[0]
        source = copy.deepcopy(self.cases[corruption["problem_id"]])
        source["gold_answer"] = "987654321"
        record = run_case(MockProvider(), self.config, source, "E2", corruption)
        prompt = record["model_calls"][0]["prompt"]
        self.assertNotIn("987654321", prompt)
        self.assertNotIn(corruption["error_type"], prompt)
        self.assertNotIn(corruption["corruption_id"], prompt)

    def test_all_strategies_logged_and_same_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch"
            with patch("builtins.print"):
                summary = run_batch(self.config, output)
            records = list(map(json.loads, (output / "runs.jsonl").read_text(encoding="utf-8").splitlines()))
            calls = list(map(json.loads, (output / "calls.jsonl").read_text(encoding="utf-8").splitlines()))
            self.assertEqual(summary["runs"], 8)
            self.assertTrue(summary["synthetic"])
            self.assertFalse(summary["usage_complete"])
            self.assertEqual(len(calls), 8)
            for record in records:
                validate_run(record)
                self.assertEqual(record["model_calls"][0]["model"], self.config["model"])
            self.assertEqual({r["corruption"]["error_type"] for r in records if r["corruption"]}, {"ARITHMETIC", "UNIT_CONVERSION"})
            with self.assertRaises(FileExistsError):
                run_batch(self.config, output)

    def test_failure_and_unparseable_records(self):
        class FailedProvider:
            def generate(self, prompt, model):
                raise TimeoutError()

        class UnparseableProvider(MockProvider):
            def generate(self, prompt, model):
                result = super().generate(prompt, model)
                result["response"] = "I cannot solve this."
                return result

        source = next(iter(self.cases.values()))
        record = run_case(FailedProvider(), self.config, source, "E1")
        validate_run(record)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["parse_status"], "NOT_RUN")
        self.assertIsNone(record["totals"]["total_tokens"])
        record = run_case(UnparseableProvider(), self.config, source, "E1")
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["parse_status"], "UNPARSEABLE")

    def test_heldout_and_integrity_guard(self):
        config = copy.deepcopy(self.config)
        config["split"] = "test"
        with self.assertRaises(ValueError):
            load_inputs(config)
        config = copy.deepcopy(self.config)
        config["dataset_manifest_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            load_inputs(config)
        config = copy.deepcopy(self.config)
        config["corruption_report_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            load_inputs(config)
        config = copy.deepcopy(self.config)
        config["experiments"] = ["E5"]
        with self.assertRaises(ValueError):
            load_inputs(config)

    def test_selection_and_unknown_usage_accounting(self):
        selected = select_corruptions(self.corruptions, 1)
        self.assertEqual(len(selected), 2)
        for count in (0, -1, 100):
            with self.assertRaises(ValueError):
                select_corruptions(self.corruptions, count)
        source = next(iter(self.cases.values()))
        record = run_case(MockProvider(), self.config, source, "E1")
        record["totals"]["total_tokens"] += 1
        with self.assertRaises(ValueError):
            validate_run(record)


if __name__ == "__main__":
    unittest.main()
