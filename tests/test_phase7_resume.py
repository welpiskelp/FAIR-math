import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fair_math import run_held_out
from fair_math.inference import MockProvider
from fair_math.prepare_data import digest, json_bytes
from fair_math.resume_held_out import continue_batch, read_source
from fair_math.validation import ROOT


class ReportedFixture(MockProvider):
    def generate(self, prompt, model):
        result = super().generate(prompt, model)
        result.update(usage_status='reported', resolved_model=model['model_id'])
        return result


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / 'source'
        self.source.mkdir()
        self.output = Path(self.temp.name) / 'output'
        self.config = json.loads((ROOT / 'configs/experiment.frozen.json').read_text())
        self.cases, corruptions = run_held_out.load_inputs(self.config)
        self.corruptions = corruptions[:1]
        self.plan = run_held_out.plan_runs(self.corruptions)
        calls = []
        e, p, c = self.plan[0]
        self.record = run_held_out.run_case(ReportedFixture(), self.config, self.cases[p], e, c, calls.append)
        self.manifest = {'split': 'test', 'freeze_manifest_sha256': self.config['freeze_manifest_sha256'],
                         'runner_sha256': digest(Path(run_held_out.__file__).read_bytes()),
                         'plan': [[e, p, c['corruption_id'] if c else None] for e, p, c in self.plan]}
        for name, data in [('config.json', self.config), ('batch_manifest.json', self.manifest)]:
            (self.source / name).write_bytes(json_bytes(data))
        (self.source / 'runs.jsonl').write_text(json.dumps(self.record) + '\n')
        (self.source / 'calls.jsonl').write_text(json.dumps(calls[0]) + '\n')

    def test_only_missing_runs_execute_and_source_is_preserved(self):
        original = {p.name: p.read_bytes() for p in self.source.iterdir()}
        provider = ReportedFixture()
        with patch('fair_math.resume_held_out.run_held_out.load_inputs', return_value=(self.cases, self.corruptions)), \
                patch('fair_math.resume_held_out.make_provider', return_value=provider), \
                patch.object(provider, 'generate', wraps=provider.generate) as generate:
            report = continue_batch(self.source, self.output, self.config)
        self.assertEqual(generate.call_count, 5)
        self.assertTrue(report['coverage_complete'])
        self.assertTrue(report['call_integrity'])
        self.assertEqual(report['runs'], 6)
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.source.iterdir()})
        records, calls, _, _ = read_source(self.output, self.config, self.plan)
        self.assertEqual(records[0], self.record)
        self.assertEqual(len(calls), 6)

    def test_orphan_call_rejected(self):
        (self.source / 'runs.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'unreconciled'):
            read_source(self.source, self.config, self.plan)

    def test_changed_plan_rejected(self):
        self.manifest['plan'].pop()
        (self.source / 'batch_manifest.json').write_bytes(json_bytes(self.manifest))
        with self.assertRaisesRegex(ValueError, 'plan'):
            read_source(self.source, self.config, self.plan)

    def test_failed_preflight_creates_no_output(self):
        with patch('fair_math.resume_held_out.run_held_out.load_inputs', return_value=(self.cases, self.corruptions)), \
                patch('fair_math.resume_held_out.make_provider', side_effect=ValueError('version changed')):
            with self.assertRaisesRegex(ValueError, 'version changed'):
                continue_batch(self.source, self.output, self.config)
        self.assertFalse(self.output.exists())
