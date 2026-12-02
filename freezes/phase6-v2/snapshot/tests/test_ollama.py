import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from fair_math.inference import OllamaProvider, call_model, make_provider
from fair_math.validation import ROOT, validate_schema


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/baselines.live.json").read_text())
        self.provider = make_provider(self.config)

    def response(self, **changes):
        payload = {"model": "qwen3:1.7b", "message": {"content": "#### 2"},
                   "done": True, "done_reason": "stop", "prompt_eval_count": 20, "eval_count": 5}
        payload.update(changes)
        return io.BytesIO(json.dumps(payload).encode())

    def test_live_config_and_native_request(self):
        validate_schema(self.config, "experiment_config")
        self.assertIsInstance(self.provider, OllamaProvider)
        with patch("fair_math.inference.urlopen", return_value=self.response()) as request:
            call = call_model(self.provider, "What is 1+1?", self.config["model"], "solve")
        req = request.call_args.args[0]
        body = json.loads(req.data)
        self.assertEqual(req.full_url, "http://localhost:11434/api/chat")
        self.assertNotIn("Authorization", req.headers)
        self.assertEqual(body["model"], "qwen3:1.7b")
        self.assertFalse(body["stream"])
        self.assertFalse(body["think"])
        self.assertEqual(body["options"], {"num_predict": 1024, "temperature": 0, "top_p": 1})
        self.assertEqual(call["total_tokens"], 25)
        self.assertEqual(call["status"], "success")
        self.assertEqual(call["resolved_model"], "qwen3:1.7b")
        self.assertEqual(request.call_count, 1)

    def test_truncation_incomplete_and_missing_usage(self):
        for changes in ({"done_reason": "length"}, {"done": False}, {"message": {"content": ""}}):
            with self.subTest(changes=changes), patch("fair_math.inference.urlopen", return_value=self.response(**changes)):
                call = call_model(self.provider, "Question", self.config["model"], "solve")
                self.assertEqual(call["status"], "failed")
        with patch("fair_math.inference.urlopen", return_value=self.response(eval_count=None)):
            call = call_model(self.provider, "Question", self.config["model"], "solve")
        self.assertEqual(call["usage_status"], "unknown")
        self.assertIsNone(call["total_tokens"])

    def test_offline_failure(self):
        with patch("fair_math.inference.urlopen", side_effect=URLError("private error")) as request:
            call = call_model(self.provider, "Question", self.config["model"], "solve")
        self.assertEqual(call["status"], "failed")
        self.assertNotIn("private error", call["error"])
        self.assertEqual(request.call_count, 1)


if __name__ == "__main__":
    unittest.main()
