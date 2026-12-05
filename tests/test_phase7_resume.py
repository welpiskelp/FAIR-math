import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fair_math import run_held_out
from fair_math.audit_held_out import audit_baselines, audit_batch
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

    def test_audit_reconstructs_prompts_even_when_call_logs_match(self):
        with patch('fair_math.audit_held_out.load_inputs', return_value=(self.cases, self.corruptions)):
            report = audit_baselines(self.source, self.config, through='E1')
            self.assertTrue(report['audit_passed'])
            self.assertFalse(report['full_coverage_complete'])
            self.record['model_calls'][0]['prompt'] = 'A different prompt'
            (self.source / 'runs.jsonl').write_text(json.dumps(self.record) + '\n')
            (self.source / 'calls.jsonl').write_text(json.dumps(self.record['model_calls'][0]) + '\n')
            report = audit_baselines(self.source, self.config, through='E1')
        self.assertTrue(report['call_integrity'])
        self.assertFalse(report['audit_passed'])
        self.assertIn([self.record['run_id'], 'prompt mismatch'], report['reconstruction_issues'])

    def test_first_half_stops_after_e3_and_keeps_full_plan(self):
        provider = ReportedFixture()
        with patch('fair_math.resume_held_out.run_held_out.load_inputs', return_value=(self.cases, self.corruptions)), \
                patch('fair_math.resume_held_out.make_provider', return_value=provider), \
                patch.object(provider, 'generate', wraps=provider.generate) as generate:
            report = continue_batch(self.source, self.output, self.config, through='E3')
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(report['runs'], 3)
        self.assertTrue(report['scope_coverage_complete'])
        self.assertFalse(report['coverage_complete'])
        self.assertEqual({k[0] for k in report['missing']}, {'E4', 'E5', 'E6'})
        scope = json.loads((self.output / 'scope_coverage.json').read_text())
        self.assertTrue(scope['coverage_complete'])
        self.assertEqual(scope['planned_runs'], 3)
        self.assertEqual(json.loads((self.output / 'batch_manifest.json').read_text()), self.manifest)
        self.assertEqual(len(read_source(self.output, self.config, self.plan)[0]), 3)

    def test_changed_plan_rejected(self):
        self.manifest['plan'].pop()
        (self.source / 'batch_manifest.json').write_bytes(json_bytes(self.manifest))
        with self.assertRaisesRegex(ValueError, 'plan'):
            read_source(self.source, self.config, self.plan)

    def test_interrupted_attempts_make_total_cost_unknown_and_bind_evidence(self):
        evidence = self.source / 'server-evidence.log'
        evidence.write_text('Interrupted request fixture')
        ledger = {'attempts': [{
            'attempt_id': 'interrupted-fixture', 'usage_status': 'unknown',
            'total_tokens': None, 'latency_ms': None,
            'evidence_file': evidence.relative_to(ROOT).as_posix(),
            'evidence_sha256': digest(evidence.read_bytes()),
        }]}
        (self.source / 'interrupted_requests.json').write_bytes(json_bytes(ledger))
        with patch('fair_math.audit_held_out.load_inputs', return_value=(self.cases, self.corruptions)):
            report = audit_batch(self.source, self.config, through='E1')
            self.assertTrue(report['audit_passed'])
            self.assertTrue(report['scope_coverage']['usage_complete'])
            self.assertFalse(report['all_attempts_usage_complete'])
            self.assertEqual(report['identified_model_attempts'], 2)
            self.assertIsNone(report['all_attempts_total_tokens'])
            self.assertIsNone(report['all_attempts_latency_ms'])
            evidence.write_text('Changed evidence')
            with self.assertRaisesRegex(ValueError, 'evidence mismatch'):
                audit_batch(self.source, self.config, through='E1')

    def test_full_audit_replays_recovery_detector_and_prompts(self):
        with patch('fair_math.resume_held_out.run_held_out.load_inputs', return_value=(self.cases, self.corruptions)), \
                patch('fair_math.resume_held_out.make_provider', return_value=ReportedFixture()):
            continue_batch(self.source, self.output, self.config)
        with patch('fair_math.audit_held_out.load_inputs', return_value=(self.cases, self.corruptions)):
            report = audit_batch(self.output, self.config)
            self.assertTrue(report['audit_passed'])
            self.assertTrue(report['full_coverage_complete'])
            records = [json.loads(line) for line in (self.output / 'runs.jsonl').read_text().splitlines()]
            adaptive = next(r for r in records if r['experiment'] == 'E5')
            adaptive['detector_output']['step_index'] = None
            oracle = next(r for r in records if r['experiment'] == 'E6')
            oracle['model_calls'][0]['prompt'] = 'Leaked reference answer'
            (self.output / 'runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            (self.output / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for r in records for c in r['model_calls']))
            report = audit_batch(self.output, self.config)
        self.assertTrue(report['call_integrity'])
        self.assertFalse(report['audit_passed'])
        self.assertIn([adaptive['run_id'], 'detector replay mismatch'], report['reconstruction_issues'])
        self.assertIn([oracle['run_id'], 'prompt mismatch'], report['reconstruction_issues'])

    def test_failed_preflight_creates_no_output(self):
        with patch('fair_math.resume_held_out.run_held_out.load_inputs', return_value=(self.cases, self.corruptions)), \
                patch('fair_math.resume_held_out.make_provider', side_effect=ValueError('version changed')):
            with self.assertRaisesRegex(ValueError, 'version changed'):
                continue_batch(self.source, self.output, self.config)
        self.assertFalse(self.output.exists())

    def test_transport_failure_needs_review_and_keeps_unknown_cost(self):
        provider = ReportedFixture()
        with patch('fair_math.resume_held_out.run_held_out.load_inputs', return_value=(self.cases, self.corruptions)), \
                patch('fair_math.resume_held_out.make_provider', return_value=provider), \
                patch.object(provider, 'generate', side_effect=RuntimeError('fixture')) as generate:
            continue_batch(self.source, self.output, self.config)
        self.assertEqual(generate.call_count, 5)
        records, _, _, _ = read_source(self.output, self.config, self.plan)
        evidence = self.output / 'failure.log'
        evidence.write_text('Transport failure diagnostic fixture')
        reviews = [{'run_id': r['run_id'], 'recorded_error': r['error'],
                    'disposition': 'retain_failed_without_retry',
                    'evidence_file': evidence.relative_to(ROOT).as_posix(),
                    'evidence_sha256': digest(evidence.read_bytes())} for r in records[1:]]
        with patch('fair_math.audit_held_out.load_inputs', return_value=(self.cases, self.corruptions)):
            report = audit_batch(self.output, self.config)
            self.assertFalse(report['phase7_complete'])
            self.assertEqual(len(report['unresolved_execution_failures']), 5)
            (self.output / 'failure_reviews.json').write_bytes(json_bytes({'reviews': reviews}))
            report = audit_batch(self.output, self.config)
            self.assertTrue(report['phase7_complete'])
            self.assertFalse(report['all_attempts_usage_complete'])
            self.assertIsNone(report['all_attempts_total_tokens'])
            self.assertEqual(report['unresolved_execution_failures'], [])
            reviews[0]['run_id'] = records[0]['run_id']
            (self.output / 'failure_reviews.json').write_bytes(json_bytes({'reviews': reviews}))
            with self.assertRaisesRegex(ValueError, 'Failure review'):
                audit_batch(self.output, self.config)

    def test_full_audit_retains_truncation_without_scoring_or_retry(self):
        provider = ReportedFixture()
        result = provider.generate('fixture', self.config['model'])
        result.update(finish_reason='length', output_tokens=1024, response='#### 0')
        with patch('fair_math.resume_held_out.run_held_out.load_inputs', return_value=(self.cases, self.corruptions)), \
                patch('fair_math.resume_held_out.make_provider', return_value=provider), \
                patch.object(provider, 'generate', return_value=result) as generate:
            report = continue_batch(self.source, self.output, self.config)
        self.assertEqual(generate.call_count, 5)
        self.assertFalse(report['all_runs_completed'])
        with patch('fair_math.audit_held_out.load_inputs', return_value=(self.cases, self.corruptions)):
            report = audit_batch(self.output, self.config)
        self.assertTrue(report['audit_passed'])
        self.assertTrue(report['phase7_complete'])
        self.assertEqual(len(report['truncated_runs']), 5)
        self.assertEqual(report['unresolved_execution_failures'], [])
        records, _, _, _ = read_source(self.output, self.config, self.plan)
        self.assertTrue(all(r['correct'] is None and r['parse_status'] == 'NOT_RUN' for r in records[1:]))
