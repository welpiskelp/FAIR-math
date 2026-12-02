import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fair_math.freeze import config_payload, local_path, verify_freeze, validation_files, verify_validation_inputs
from fair_math.prepare_data import digest, json_bytes
from fair_math.validation import ROOT


class FreezeTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "source.py"
        source.write_text("original")
        snapshot = root / "freeze/snapshot/source.py"
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(source.read_bytes())
        config = {"frozen": True, "model": {"model_id": "qwen3:1.7b"}}
        manifest = {"config_sha256": digest(json_bytes(config)),
                    "locked_files": {"source.py": digest(source.read_bytes())},
                    "model_identity": {"name": "qwen3:1.7b", "digest": "weights", "ollama_version": "version"}}
        path = root / "freeze/manifest.json"
        path.write_bytes(json_bytes(manifest))
        config.update(freeze_manifest="freeze/manifest.json", freeze_manifest_sha256=digest(path.read_bytes()))
        return config, manifest

    def test_valid_freeze_and_model_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, manifest = self.fixture(root)
            with patch("fair_math.freeze.model_identity", return_value=manifest["model_identity"]) as identity:
                self.assertEqual(verify_freeze(config, True, root), manifest)
                identity.assert_called_once_with(config)
            self.assertEqual(digest(json_bytes(config_payload(config))), manifest["config_sha256"])

    def test_settings_manifest_and_source_changes_rejected(self):
        for target in ("settings", "manifest", "source", "snapshot"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config, _ = self.fixture(root)
                if target == "settings":
                    config["model"]["model_id"] = "changed"
                else:
                    path = {"manifest": "freeze/manifest.json", "source": "source.py",
                            "snapshot": "freeze/snapshot/source.py"}[target]
                    (root / path).write_text("changed")
                with self.assertRaises(ValueError):
                    verify_freeze(config, root=root)

    def test_model_or_server_drift_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, manifest = self.fixture(root)
            for field in ("digest", "ollama_version"):
                identity = copy.deepcopy(manifest["model_identity"])
                identity[field] = "changed"
                with patch("fair_math.freeze.model_identity", return_value=identity), self.assertRaises(ValueError):
                    verify_freeze(config, True, root)

    def test_unfrozen_and_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            verify_freeze({"frozen": False})
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            local_path("../outside", Path(directory))

    def test_frozen_provider_checks_before_inference(self):
        from fair_math.inference import make_provider
        with patch("fair_math.freeze.verify_freeze", side_effect=ValueError("drift")) as verify:
            with self.assertRaisesRegex(ValueError, "drift"):
                make_provider({"frozen": True, "model": {"provider": "ollama"}})
            verify.assert_called_once()

    def test_full_offline_audit_and_tampered_call_rejection(self):
        from fair_math.run_recovery import run_batch
        from fair_math.validate_development import audit_batch
        config = json.loads((ROOT / "configs/recovery.mock.json").read_text())
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            output = Path(directory) / "batch"
            run_batch(config, output, per_type=None)
            _, records, summary = audit_batch(output, True)
            self.assertEqual(len(records), 474)
            self.assertEqual(summary["types"], {"ARITHMETIC": 77, "UNIT_CONVERSION": 2})
            path = output / "calls.jsonl"
            calls = [json.loads(line) for line in path.read_text().splitlines()]
            calls[0]["response"] = "tampered"
            path.write_text("\n".join(json.dumps(c) for c in calls))
            with self.assertRaisesRegex(ValueError, "Call log mismatch"):
                audit_batch(output, True)

    def test_sample_cannot_claim_full_offline_coverage(self):
        from fair_math.run_recovery import run_batch
        from fair_math.validate_development import audit_batch
        config = json.loads((ROOT / "configs/recovery.mock.json").read_text())
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            output = Path(directory) / "batch"
            run_batch(config, output)
            with self.assertRaisesRegex(ValueError, "Full offline coverage"):
                audit_batch(output, True)

    def test_freeze_rejects_stale_or_incomplete_validation_inputs(self):
        for change in ("edit", "add", "remove", "omit_inventory", "analysis"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for name in ("fair_math/source.py", "configs/dataset.json", "configs/analysis.json", "requirements.txt"):
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("original")
                evidence = {"validated_files_sha256": validation_files(root)}
                verify_validation_inputs(evidence, root)
                if change == "edit":
                    (root / "fair_math/source.py").write_text("changed")
                elif change == "add":
                    (root / "fair_math/new.py").write_text("new")
                elif change == "remove":
                    (root / "fair_math/source.py").unlink()
                elif change == "analysis":
                    (root / "configs/analysis.json").write_text("changed")
                else:
                    evidence.clear()
                with self.assertRaisesRegex(ValueError, "revalidate before freezing"):
                    verify_validation_inputs(evidence, root)

    def test_detector_audit_rebuilds_counts_and_predictions(self):
        from fair_math.evaluate_detector import evaluate
        from fair_math.validate_development import audit_detector
        config = json.loads((ROOT / "configs/baselines.mock.json").read_text())
        for change in ("counts", "labels"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "detector"
                expected = evaluate(config, output)
                self.assertEqual(audit_detector(output, config), expected)
                if change == "counts":
                    expected["counts"]["clean_control"] = 0
                else:
                    path = output / "predictions.jsonl"
                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    rows[0]["expected_category"] = "NONE"
                    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
                    expected["predictions_sha256"] = digest(path.read_bytes())
                (output / "report.json").write_bytes(json_bytes(expected))
                with self.assertRaisesRegex(ValueError, "does not reproduce"):
                    audit_detector(output, config)


if __name__ == "__main__":
    unittest.main()
